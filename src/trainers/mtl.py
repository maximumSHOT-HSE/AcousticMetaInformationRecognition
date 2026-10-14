import pytorch_lightning as pl
from src.utils import load_class_by_args, load_state_dict
import os
from torch.utils.data import ConcatDataset, DataLoader
import numpy as np
import torch
from copy import deepcopy
from src.data.concat_batch_sampler import ConcatDatasetBatchSampler
from src.data.collators import pad_to_max_len_collate_fn
from collections import defaultdict
from src.losses.weighted_losses import NashMTL
from pydantic.utils import deep_update
from hydra.utils import instantiate
from omegaconf import OmegaConf
import argparse
from src.trainers.cross_pairs import sample_cross_targets


def init_mtl_model(mtl_net, seed):
    torch.manual_seed(seed)
    for name, param in sorted(mtl_net.common.named_parameters(), key=lambda x: x[0]):
        if len(param.shape) >= 2:
            torch.nn.init.kaiming_uniform_(param, nonlinearity="relu")
        else:
            if "bias" in name:
                torch.nn.init.zeros_(param)
    
    for decoder in mtl_net.task_specific:
        torch.manual_seed(seed)
        for name, param in sorted(decoder.named_parameters(), key=lambda x: x[0]):
            if len(param.shape) >= 2:
                torch.nn.init.kaiming_uniform_(param, nonlinearity="relu")
            else:
                if "bias" in name:
                    torch.nn.init.zeros_(param)


class MTL(pl.LightningModule):

    def __init__(
        self,
        exp_dir,
        net,
        train_dl,
        val_dl,
        optimizer,
        lr_scheduler,
        weight_scheduler=None,
        net_ckpt_path=None,
        task_mix: dict = {"type": "soft"},
        pruner=None,
        seed=100,
        cross_mean_teacher: dict = None,
        ema_factor: float = 0.999,
        distributed_data: bool = False,
    ):
        super().__init__()

        if cross_mean_teacher is not None and weight_scheduler is None:
            raise ValueError("cross_mean_teacher requires model.weight_scheduler")

        self.net = net
        self.net.set_task_id(0)  # for pruning
        init_mtl_model(self.net, seed)

        self.teacher_net = deepcopy(net)
        self.teacher_net.set_task_id(0)

        if net_ckpt_path is not None:
            print(f"Load weights from: {net_ckpt_path}")
            load_state_dict(self.net, net_ckpt_path, "net.")
            load_state_dict(self.teacher_net, net_ckpt_path, "teacher_net.")

        if pruner is not None:
            self.net = pruner(self.net)
            # Keep teacher parameters and task masks aligned with the student.
            self.teacher_net = pruner(self.teacher_net)

        self.teacher_net.requires_grad_(False)

        self.distributed_data = distributed_data
        self.data_seed = seed
        self._distributed_loaders_ready = False

        self.train_dl = self.build_dataloader(train_dl)
        self.val_dl = self.build_dataloader(val_dl)

        self.clear_buffers()

        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.weight_scheduler = weight_scheduler
        self.exp_dir = exp_dir
        self.task_mix = task_mix
        self.cross_mean_teacher = cross_mean_teacher
        self.ema_factor = ema_factor

    def clear_buffers(self):
        self.val_steps_buffers = defaultdict(list)

    def setup(self, stage=None):
        if not self.distributed_data or self.trainer.world_size <= 1:
            return
        if self._distributed_loaders_ready:
            return
        from src.data.distributed_mtl import distributed_train_loader, distributed_val_loader
        if self.train_dl is not None:
            self.train_dl = distributed_train_loader(
                self.train_dl, self.trainer.world_size, self.global_rank, self.data_seed)
        if self.val_dl is not None:
            self.val_dl = distributed_val_loader(
                self.val_dl, self.trainer.world_size, self.global_rank)
        self._distributed_loaders_ready = True

    def on_train_epoch_start(self):
        if self._distributed_loaders_ready and self.train_dl is not None:
            self.train_dl.batch_sampler.set_epoch(self.current_epoch)

    def build_dataloader(self, dl):
        if dl is None:
            return dl

        dl["_target_"] = dl["name"]
        del dl["name"]
        
        samplers = []
        for i, ds in enumerate(dl["dataset"]["datasets"]):
            ds["_target_"] = ds["name"]
            del ds["name"]
            ds["dataset_id"] = i
            print(ds, flush=True)
            dl["dataset"]["datasets"][i] = instantiate(ds)
            samplers.append(dl["dataset"]["datasets"][i].get_random_sampler())

        dl["dataset"]["_target_"] = dl["dataset"]["name"]
        del dl["dataset"]["name"]
        
        dl["batch_sampler"]["_target_"] = dl["batch_sampler"]["name"]
        del dl["batch_sampler"]["name"]
        dl["batch_sampler"]["samplers"] = samplers

        dl = instantiate(dl)
        
        print(f"len of dataloader = {len(dl)}")
        print(f"len of dataset = {len(dl.dataset)}")
        
        return dl
  
    def configure_optimizers(self):
        optimizer_cfg = OmegaConf.to_container(self.optimizer, resolve=False)
        optimizer_cfg["_target_"] = optimizer_cfg["name"]
        del optimizer_cfg["name"]
        optimizer_cfg["params"] = self.net.parameters()
        self.optimizer = instantiate(optimizer_cfg)
        
        lr_scheduler_cfg = OmegaConf.to_container(self.lr_scheduler, resolve=False)
        lr_scheduler_cfg["_target_"] = lr_scheduler_cfg["name"]
        del lr_scheduler_cfg["name"]
        lr_scheduler_cfg["optimizer"] = self.optimizer
        self.lr_scheduler = instantiate(lr_scheduler_cfg)

        if self.weight_scheduler is not None:
            weight_scheduler_cfg = OmegaConf.to_container(self.weight_scheduler, resolve=False)
            weight_scheduler_cfg["_target_"] = weight_scheduler_cfg["name"]
            del weight_scheduler_cfg["name"]
            self.weight_scheduler = instantiate(weight_scheduler_cfg)

        opts = {
            "optimizer": self.optimizer,
            "lr_scheduler": {
                "scheduler": self.lr_scheduler,
                "interval": "step"
            }
        }
        return opts

    def update_ema(self, alpha, global_step, model, ema_model):
        alpha = min(1 - 1 / (global_step + 1), alpha)
        for model_params, ema_params in zip(model.parameters(), ema_model.parameters()):
            ema_params.data.mul_(alpha).add_(model_params.data, alpha=1 - alpha)

    def on_before_zero_grad(self, *args, **kwargs):
        if self.weight_scheduler is not None:
            self.update_ema(
                self.ema_factor,
                self.weight_scheduler.get_step_num(),
                self.net,
                self.teacher_net,
            )

    def training_step(self, batch, batch_indx):
        dataset_ids = list(range(len(self.train_dataloader().dataset.datasets)))

        losses = []
        cross_mean_teacher_losses = []

        for dataset_id in dataset_ids:
            dataset_batch = {
                c: [x for x, i in zip(xs, batch["dataset_id"]) if i == dataset_id]
                for c, xs in batch.items()
            }
            input_data = self.net.prepare_input_data(task_id=dataset_id, batch=dataset_batch)
            if input_data is not None:
                self.net.set_task_id(task_id=dataset_id)  # important for mtl pruning
                student_features = (
                    self.net.forward_common(**input_data)
                    if self.net.can_reuse_common() else None
                )
                student_model_output = (
                    self.net.forward_head(dataset_id, student_features, **input_data)
                    if student_features is not None
                    else self.net(task_id=dataset_id, **input_data)
                )

                model_loss = self.net.calculate_loss(
                    task_id=dataset_id,
                    student_model_output=student_model_output,
                    input_data=input_data,
                    batch=dataset_batch,
                )
            else:
                model_loss = torch.tensor(0.0)

            losses.append(model_loss)
            
            if self.cross_mean_teacher is not None and input_data is not None:
                target_ids, pair_weight = sample_cross_targets(
                    dataset_ids, dataset_id,
                    self.cross_mean_teacher.get("targets_per_source"),
                )
                with torch.no_grad():
                    self.teacher_net.set_task_id(dataset_id)
                    teacher_features = (
                        self.teacher_net.forward_common(**input_data)
                        if self.teacher_net.can_reuse_common() else None
                    )
                for model_id in target_ids:
                    self.net.set_task_id(task_id=model_id)  # for mtl pruning
                    student_model_output = (
                        self.net.forward_head(model_id, student_features, **input_data)
                        if student_features is not None
                        else self.net(task_id=model_id, **input_data)
                    )

                    with torch.no_grad():
                        self.teacher_net.set_task_id(model_id)
                        teacher_model_output = (
                            self.teacher_net.forward_head(model_id, teacher_features, **input_data)
                            if teacher_features is not None
                            else self.teacher_net(task_id=model_id, **input_data)
                        )

                    distillation_loss = self.net.calculate_distillation_loss(
                        task_id=model_id,
                        student_model_output=student_model_output,
                        teacher_model_output=teacher_model_output
                    )
                    cross_mean_teacher_losses.append(distillation_loss * pair_weight)

        if self.task_mix.type == "hard":
            task_id = np.random.choice(a=dataset_ids, p=self.task_mix.probs)
            supervised_loss = losses[task_id]
        elif self.task_mix.type == "choose":
            supervised_loss = losses[self.task_mix.task_id]
        elif self.task_mix.type == "soft":
            supervised_loss = sum(loss_value * coef for loss_value, coef in zip(losses, self.task_mix.probs))
        elif self.task_mix.type == "nash":
            nash_mtl = NashMTL(n_tasks=len(losses), device=losses[0].device)
            supervised_loss, _ = nash_mtl.get_weighted_loss(
                losses=losses,
                shared_parameters=list(self.net.get_shared_parameters())
            )
        else:
            raise ValueError(f"Unrecognized task mixing: {self.task_mix.type}")

        total_loss = supervised_loss

        if self.cross_mean_teacher is not None:
            self.log("train/cross_pairs", float(len(cross_mean_teacher_losses)))
            cross_mean_teacher_loss = sum(cross_mean_teacher_losses)
            cross_mean_teacher_weight = self.weight_scheduler._get_lr() * self.cross_mean_teacher.max_weight

            self.log("train/cross_mean_teacher_loss", cross_mean_teacher_loss)
            self.log("train/cross_mean_teacher_weight", cross_mean_teacher_weight)

            total_loss = supervised_loss + cross_mean_teacher_loss * cross_mean_teacher_weight

        self.log("train/supervised_loss", supervised_loss)
        self.log("train/total_loss", total_loss)
        for i, loss_value in enumerate(losses):
            self.log(f"train/loss_{i}", loss_value)

        return total_loss

    def lr_scheduler_step(self, *args, **kwargs):
        self.lr_scheduler.step()
        if self.weight_scheduler is not None:
            self.weight_scheduler.step()

    def validation_step(self, batch, batch_indx):
        dataset_ids = set(torch.stack(batch["dataset_id"]).reshape(-1).tolist())

        with torch.no_grad():
            for dataset_id in dataset_ids:
                dataset_batch = {
                    c: [x for x, i in zip(xs, batch["dataset_id"]) if i == dataset_id]
                    for c, xs in batch.items()
                }
                input_data = self.net.prepare_input_data(task_id=dataset_id, batch=dataset_batch)
                self.net.set_task_id(task_id=dataset_id)  # important for mtl pruning
                student_model_output = self.net(task_id=dataset_id, **input_data)
                model_results = self.net.validate(
                    task_id=dataset_id,
                    model_output=student_model_output,
                    input_data=input_data,
                    batch=dataset_batch
                )
                if self._distributed_loaders_ready:
                    from src.data.distributed_mtl import cpu_tree
                    indices = [int(i) for i in dataset_batch['_validation_index']]
                    self.val_steps_buffers[dataset_id].append((indices, cpu_tree(model_results)))
                else:
                    self.val_steps_buffers[dataset_id].append(model_results)

    def on_validation_epoch_end(self):
        if self._distributed_loaders_ready:
            self._distributed_validation_end()
            self.clear_buffers()
            return
        if os.environ.get("DEBUG") or (not self.trainer.sanity_checking):
            logs = {}
            for dataset_id, val_steps in self.val_steps_buffers.items():
                task_logs = self.net.collect_validation_metrics(
                    task_id=dataset_id,
                    val_steps=val_steps,
                    dataset=self.val_dataloader().dataset.datasets[dataset_id]
                )
                for log_name, log_value in task_logs.items():
                    logs[f"val/ds_id_{dataset_id}.{log_name}"] = log_value
            print(logs)
            self.log_dict(logs)

        self.clear_buffers()

    def _distributed_validation_end(self):
        from src.data.distributed_mtl import merge_validation_records
        import torch.distributed as dist
        if self.trainer.sanity_checking and not os.environ.get('DEBUG'):
            return
        # Only rank zero materializes all predictions and runs expensive SED scoring.
        gathered = [None] * dist.get_world_size() if self.global_rank == 0 else None
        dist.gather_object(dict(self.val_steps_buffers), gathered, dst=0)
        payload = [None]
        if self.global_rank == 0:
            try:
                logs = {}
                for task_id, batches in merge_validation_records(gathered).items():
                    metrics = self.net.collect_validation_metrics(
                        task_id=task_id, val_steps=batches,
                        dataset=self.val_dl.dataset.datasets[task_id])
                    logs.update({f'val/ds_id_{task_id}.{k}': v for k, v in metrics.items()})
                payload[0] = (logs, None)
            except Exception as error:
                payload[0] = ({}, repr(error))
        # All ranks need identical monitor values for checkpoint callbacks.
        dist.broadcast_object_list(payload, src=0)
        logs, error = payload[0]
        if error is not None:
            raise RuntimeError(f'Distributed validation failed on rank zero: {error}')
        self.log_dict(logs, sync_dist=False)

    def predict_step(self, batch, batch_idx: int, dataloader_idx: int = None):
        dataset_ids = set(torch.stack(batch["dataset_id"]).reshape(-1).tolist())
        result = {}
        with torch.no_grad():
            for dataset_id in dataset_ids:
                input_data = self.net.prepare_input_data(
                    task_id=dataset_id,
                    batch={
                        c: [x for x, i in zip(xs, batch["dataset_id"]) if i == dataset_id]
                        for c, xs in batch.items()
                    }
                )
                self.net.set_task_id(task_id=dataset_id)  # important for mtl pruning
                teacher_model_output = self.net(task_id=dataset_id, **input_data)
                result[dataset_id] = self.net.predict(
                    task_id=dataset_id,
                    model_output=teacher_model_output,
                    # model_output=student_model_output,
                    input_data=input_data,
                    batch={
                        c: [x for x, i in zip(xs, batch["dataset_id"]) if i == dataset_id]
                        for c, xs in batch.items()
                    }
                )

        return result

    def train_dataloader(self):
        return self.train_dl

    def val_dataloader(self):
        return self.val_dl

    def post_process_predictions(self, *args, **kwargs):
        # assert len(self.val_dataloader().dataset.datasets) == 1
        self.net.post_process_predictions(datasets=self.val_dataloader().dataset.datasets, *args, **kwargs)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser.parse_args()
    

if __name__ == "__main__":
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    mtl = instantiate(cfg.model)
    for name, param in mtl.named_parameters():
        print(name, param.shape, param.mean().item())
