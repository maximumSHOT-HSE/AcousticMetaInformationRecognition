import pytorch_lightning as pl
from src.utils import load_class_by_args, load_state_dict
from omegaconf import OmegaConf
import os
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler
from src.data.dcase_2024_task_1.dataset import DCASE2024Task1Dataset
import numpy as np
import torch
import torch.nn.functional as F
from copy import deepcopy
import sed_scores_eval
import tempfile
from src.data.augs import mixstyle
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from src.data.concat_batch_sampler import ConcatDatasetBatchSampler
from src.data.collators import pad_to_max_len_collate_fn
from collections import defaultdict
from src.losses.weighted_losses import NashMTL


class MTL(pl.LightningModule):

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.features_extractor = load_class_by_args(cfg.features_extractor)

        self.net = load_class_by_args(cfg.net)
        self.teacher_net = load_class_by_args(cfg.net)
        if "init_net" in cfg:
            state_dict_path = os.path.join(cfg.exp_dir, cfg.init_net)
            print(f"Load weights from: {state_dict_path}")
            load_state_dict(self.net, state_dict_path, "net.")
            load_state_dict(self.teacher_net, state_dict_path, "teacher_net.")

        assert self.cfg.ema_factor is not None

        self.train_dl = self.build_dataloader(cfg.train_ds) if "train_ds" in cfg else None
        self.val_dl = self.build_dataloader(cfg.val_ds) if "val_ds" in cfg else None

        self.clear_buffers()

        self.weight_scheduler = load_class_by_args(self.cfg.weight_scheduler)

        self.distillation_model = None
        if "distillation_model" in cfg:
            self.distillation_model = load_class_by_args(cfg.distillation_model.net)
            print(f"Init distillation model: {self.distillation_model.__class__}")
            if "init_from" in cfg.distillation_model:
                state_dict_path = os.path.join(cfg.exp_dir, cfg.distillation_model.init_from)
                print(f"Init distillation model from: {state_dict_path}")
                load_state_dict(self.distillation_model, state_dict_path, "teacher_net.")

    def clear_buffers(self):
        self.val_steps_buffers = defaultdict(list)

    def build_dataloader(self, cfg):
        task_datasets = [
            load_class_by_args(dataset_cfg, add_args={
                "features_extractor": self.features_extractor,
                "dataset_id": i
            })
            for i, dataset_cfg in enumerate(cfg.datasets)
        ]
        if cfg.use_custom_batch_sampler:
            datasets_samplers = [ds.get_random_sampler() for ds in task_datasets]
        return DataLoader(
            ConcatDataset(task_datasets),
            batch_sampler=ConcatDatasetBatchSampler(datasets_samplers, cfg.batch_sizes) if cfg.use_custom_batch_sampler else None,
            collate_fn=pad_to_max_len_collate_fn,
            **cfg.dataloader
        )
    
    def configure_optimizers(self):
        self.optimizer = load_class_by_args(self.cfg.optimizer, add_args={"params": self.net.parameters()})
        self.lr_scheduler = load_class_by_args(self.cfg.lr_scheduler, add_args={"optimizer": self.optimizer})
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
        self.update_ema(
            self.cfg.ema_factor,
            self.weight_scheduler.get_step_num(),
            self.net,
            self.teacher_net,
        )

    def training_step(self, batch, batch_indx):
        dataset_ids = list(range(len(self.train_dataloader().dataset.datasets)))

        losses = []
        cross_mean_teacher_losses = []

        for dataset_id in dataset_ids:
            input_data = self.net.prepare_input_data(
                task_id=dataset_id,
                batch={
                    c: [x for x, i in zip(xs, batch["dataset_id"]) if i == dataset_id]
                    for c, xs in batch.items()
                }
            )  # TODO: add input data preparation for distillation model
            if input_data is not None:
                student_model_output = self.net(task_id=dataset_id, **input_data)

                with torch.no_grad():
                    teacher_model_output = self.teacher_net(task_id=dataset_id, **input_data) if self.cfg.ema_factor is not None and self.cfg.ema_factor > 0.0 else None
                    distillation_model_output = self.distillation_model(task_id=dataset_id, **input_data) if self.distillation_model is not None else None

                model_loss = self.net.calculate_loss(
                    task_id=dataset_id,
                    student_model_output=student_model_output,
                    teacher_model_output=teacher_model_output,
                    distillation_model_output=distillation_model_output,
                    input_data=input_data,
                    batch={
                        c: [x for x, i in zip(xs, batch["dataset_id"]) if i == dataset_id]
                        for c, xs in batch.items()
                    },
                    weight=self.weight_scheduler._get_lr(),
                    distillation_weight=self.weight_scheduler._get_lr() * (self.cfg.distillation_model.max_weight if self.distillation_model is not None else 0)
                )

                if model_loss is None:
                    debug_dir = "/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/debug"
                    print(f"DEBUG NAN CALC LOSS: {input_data['filename']}", flush=True)

                    input_path = os.path.join(debug_dir, "input.ckpt")
                    output_path = os.path.join(debug_dir, "output.ckpt")
                    model_path = os.path.join(debug_dir, "model.ckpt")
                    torch.save({
                        k: deepcopy(v).cpu() if isinstance(v, torch.Tensor) else v
                        for k, v in input_data.items()
                    }, input_path)
                    
                    torch.save(tuple(map(lambda x: x.to("cpu") if x is not None else None, student_model_output)), 
                               output_path)

                    torch.save(self.cpu(), model_path)

                    print("OK", flush=True)
                    exit(0)
            else:
                model_loss = torch.tensor(0.0)

            losses.append(model_loss)

            if "cross_mean_teacher" in self.cfg and input_data is not None:
                for model_id in dataset_ids:
                    student_model_output = self.net(task_id=model_id, **input_data)
                    
                    with torch.no_grad():
                        teacher_model_output = self.teacher_net(task_id=model_id, **input_data)
                    
                    distillation_loss = self.net.calculate_distillation_loss(
                        task_id=model_id, 
                        student_model_output=student_model_output,
                        teacher_model_output=teacher_model_output
                    )
                    cross_mean_teacher_losses.append(distillation_loss)

        if self.cfg.task_mix.type == "hard":
            task_id = np.random.choice(a=dataset_ids, p=self.cfg.task_mix.probs)
            supervised_loss = losses[task_id]
        elif self.cfg.task_mix.type == "choose":
            supervised_loss = losses[self.cfg.task_mix.task_id]
        elif self.cfg.task_mix.type == "soft":
            supervised_loss = sum(loss_value * coef for loss_value, coef in zip(losses, self.cfg.task_mix.probs))
        elif self.cfg.task_mix.type == "nash":
            nash_mtl = NashMTL(n_tasks=len(losses), device=losses[0].device)
            supervised_loss, _ = nash_mtl.get_weighted_loss(
                losses=losses,
                shared_parameters=list(self.net.get_shared_parameters())
            )
        else:
            raise ValueError(f"Unrecognized task mixing: {self.cfg.task_mix.type}")

        cross_mean_teacher_loss = sum(cross_mean_teacher_losses)
        
        cross_mean_teacher_weight = 0
        if "cross_mean_teacher" in self.cfg:
            cross_mean_teacher_weight = self.weight_scheduler._get_lr() * self.cfg.cross_mean_teacher.max_weight

        total_loss = supervised_loss + cross_mean_teacher_loss * cross_mean_teacher_weight
        
        if "cross_distillation" in self.cfg:
            cross_distillation_loss = 0
            for edge in self.cfg.cross_distillation.edges:
                input_data = self.net.prepare_input_data(
                    task_id=edge.net_task_id,
                    batch={
                        c: [x for x, i in zip(xs, batch["dataset_id"]) if i == edge.data_task_id]
                        for c, xs in batch.items()
                    }
                )
                student_model_output = self.net(task_id=edge.net_task_id, **input_data)
                with torch.no_grad():
                    cross_distillation_model_output = self.distillation_model(
                        task_id=edge.distillation_model_task_id, **input_data)
                cross_distillation_loss += self.net.calculate_distillation_loss(
                    task_id=edge.net_task_id,
                    student_model_output=student_model_output,
                    teacher_model_output=cross_distillation_model_output
                ) * edge.weight

            total_loss += cross_distillation_loss
            self.log("train/cross_distillation_loss", cross_distillation_loss)


        self.log("train/supervised_loss", supervised_loss)
        self.log("train/self_supervised_loss", cross_mean_teacher_loss)
        self.log("train/weight", cross_mean_teacher_weight)
        self.log("train/total_loss", total_loss)
        self.log("train/weight_scheduler_lr", self.weight_scheduler._get_lr())
        for i, loss_value in enumerate(losses):
            self.log(f"train/loss_{i}", loss_value)

        return total_loss

    def lr_scheduler_step(self, *args, **kwargs):
        self.lr_scheduler.step()
        self.weight_scheduler.step()

    def validation_step(self, batch, batch_indx):
        dataset_ids = set(torch.stack(batch["dataset_id"]).reshape(-1).tolist())

        with torch.no_grad():
            for dataset_id in dataset_ids:
                input_data = self.teacher_net.prepare_input_data(
                    task_id=dataset_id,
                    batch={
                        c: [x for x, i in zip(xs, batch["dataset_id"]) if i == dataset_id]
                        for c, xs in batch.items()
                    }
                )
                teacher_model_output = self.teacher_net(task_id=dataset_id, **input_data)
                # student_model_output = self.net(task_id=dataset_id, **input_data)
                model_results = self.teacher_net.validate(
                    task_id=dataset_id,
                    model_output=teacher_model_output,
                    # model_output=student_model_output,
                    input_data=input_data,
                    batch={
                        c: [x for x, i in zip(xs, batch["dataset_id"]) if i == dataset_id]
                        for c, xs in batch.items()
                    }
                )
                self.val_steps_buffers[dataset_id].append(model_results)

    def on_validation_epoch_end(self):
        if os.environ.get("DEBUG") or (not self.trainer.sanity_checking):
            logs = {}
            for dataset_id, val_steps in self.val_steps_buffers.items():
                task_logs = self.teacher_net.collect_validation_metrics(
                    task_id=dataset_id,
                    val_steps=val_steps,
                    dataset=self.val_dataloader().dataset.datasets[dataset_id]
                )
                for log_name, log_value in task_logs.items():
                    logs[f"val/ds_id_{dataset_id}.{log_name}"] = log_value
            print(logs)
            self.log_dict(logs)

        self.clear_buffers()

    def predict_step(self, batch, batch_idx: int, dataloader_idx: int = None):
        dataset_ids = set(torch.stack(batch["dataset_id"]).reshape(-1).tolist())
        result = {}
        with torch.no_grad():
            for dataset_id in dataset_ids:
                input_data = self.teacher_net.prepare_input_data(
                    task_id=dataset_id,
                    batch={
                        c: [x for x, i in zip(xs, batch["dataset_id"]) if i == dataset_id]
                        for c, xs in batch.items()
                    }
                )
                teacher_model_output = self.teacher_net(task_id=dataset_id, **input_data)
                # student_model_output = self.net(task_id=dataset_id, **input_data)
                result[dataset_id] = self.teacher_net.predict(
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
        self.teacher_net.post_process_predictions(datasets=self.val_dataloader().dataset.datasets, *args, **kwargs)
