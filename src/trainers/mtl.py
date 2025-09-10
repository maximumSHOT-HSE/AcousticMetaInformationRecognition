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


class MTL(pl.LightningModule):

    def __init__(
        self,
        exp_dir,
        net,
        train_dl,
        val_dl,
        optimizer,
        lr_scheduler,
        net_ckpt_path=None,
        task_mix: dict = {"type": "soft"},
        pruner=None,
    ):
        super().__init__()

        self.net = net
        self.net.set_task_id(0)  # for pruning

        if pruner is not None:
            self.net = pruner(self.net)

        if net_ckpt_path is not None:
            print(f"Load weights from: {net_ckpt_path}")
            load_state_dict(self.net, net_ckpt_path, "net.")

        self.train_dl = self.build_dataloader(train_dl)
        self.val_dl = self.build_dataloader(val_dl)

        self.clear_buffers()

        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.exp_dir = exp_dir
        self.task_mix = task_mix

    def clear_buffers(self):
        self.val_steps_buffers = defaultdict(list)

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

        opts = {
            "optimizer": self.optimizer,
            "lr_scheduler": {
                "scheduler": self.lr_scheduler,
                "interval": "step"
            }
        }
        return opts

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
                student_model_output = self.net(task_id=dataset_id, **input_data)

                model_loss = self.net.calculate_loss(
                    task_id=dataset_id,
                    student_model_output=student_model_output,
                    input_data=input_data,
                    batch=dataset_batch,
                )
            else:
                model_loss = torch.tensor(0.0)

            losses.append(model_loss)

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

        self.log("train/supervised_loss", supervised_loss)
        self.log("train/total_loss", total_loss)
        for i, loss_value in enumerate(losses):
            self.log(f"train/loss_{i}", loss_value)

        return total_loss

    def lr_scheduler_step(self, *args, **kwargs):
        self.lr_scheduler.step()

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
                self.val_steps_buffers[dataset_id].append(model_results)

    def on_validation_epoch_end(self):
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
    print(mtl)
    batch = next(iter(mtl.train_dataloader()))
    print(batch)
    print(mtl.training_step(batch, 0))
    
    mtl.eval()
    
    x = torch.randn((16, 1, 101, 64))
    
    mtl.net.set_task_id(task_id=0)
    y1 = mtl.net(task_id=0, x=x)
    
    print("=" * 100)
    for name, module in mtl.net.named_modules():
        if hasattr(module, "weight"):
            print(name, module.weight.mean())
    
    mtl.net.set_task_id(task_id=0)
    y1_2 = mtl.net(task_id=0, x=x)
    
    print("=" * 100)
    for name, module in mtl.net.named_modules():
        if hasattr(module, "weight"):
            print(name, module.weight.mean())
    
    mtl.net.set_task_id(task_id=1)
    y2 = mtl.net(task_id=1, x=x)
    
    print("=" * 100)
    for name, module in mtl.net.named_modules():
        if hasattr(module, "weight"):
            print(name, module.weight.mean())
            
    mtl.net.set_task_id(task_id=2)
    y3 = mtl.net(task_id=2, x=x)
    
    print("=" * 100)
    for name, module in mtl.net.named_modules():
        if hasattr(module, "weight"):
            print(name, module.weight.mean())

    print("=" * 100)

    print("y1:", y1.shape, y1.mean())
    print("y1_2:", y1_2.shape, y1_2.mean())
    print("y2:", y2.shape, y2.mean())
    print("y3:", y3.shape, y3.mean())
