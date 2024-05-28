import pytorch_lightning as pl
from src.utils import load_class_by_args, load_class_by_config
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
from src.data.dcase_2024_task_4.collators import pad_to_max_len_collate_fn
from collections import defaultdict


class ASC_SED_Supervised(pl.LightningModule):

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.features_extractor = load_class_by_args(cfg.features_extractor)
        self.net = load_class_by_args(cfg.net)
        self.train_dl = self.build_dataloader(cfg.train_ds) if "train_ds" in cfg else None
        self.val_dl = self.build_dataloader(cfg.val_ds) if "val_ds" in cfg else None
        
        self.clear_buffers()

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

    def take_log(self, mels):
        return (mels + 1e-5).log() / 10

    def training_step(self, batch, batch_indx):
        dataset_ids = set(torch.stack(batch["dataset_id"]).reshape(-1).tolist())
        
        losses = []
        for dataset_id in dataset_ids:
            mel_spec = torch.stack([
                x
                for x, i in zip(batch["mel_spec"], batch["dataset_id"])
                if i == dataset_id
            ])  # [batch_size, n_mels, T]
            mel_spec = torch.transpose(mel_spec, 1, 2)  # [batch_size, T, n_mels]
            mel_spec = mel_spec.unsqueeze(dim=1)  # [batch_size, 1, T, n_mels]
            log_mel_spec = self.take_log(mel_spec)

            label = torch.stack([
                x
                for x, i in zip(batch["label"], batch["dataset_id"])
                if i == dataset_id
            ])
            model_output = self.net(log_mel_spec, task_id=dataset_id)
            model_loss = self.net.calculate_loss(dataset_id, model_output=model_output, label=label)
            losses.append(model_loss)

        total_loss = sum(loss_value * coef for loss_value, coef in zip(losses, self.cfg.loss.weights))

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
                mel_spec = torch.stack([
                    x
                    for x, i in zip(batch["mel_spec"], batch["dataset_id"])
                    if i == dataset_id
                ])  # [batch_size, n_mels, T]
                mel_spec = torch.transpose(mel_spec, 1, 2)  # [batch_size, T, n_mels]
                mel_spec = mel_spec.unsqueeze(dim=1)  # [batch_size, 1, T, n_mels]
                log_mel_spec = self.take_log(mel_spec)

                label = torch.stack([
                    x
                    for x, i in zip(batch["label"], batch["dataset_id"])
                    if i == dataset_id
                ])
                model_output = self.net(log_mel_spec, task_id=dataset_id)
                model_results = self.net.validate(
                    dataset_id,
                    model_output=model_output,
                    label=label,
                    batch={
                        c: [x for x, i in zip(xs, batch["dataset_id"]) if i == dataset_id]
                        for c, xs in batch.items()
                    }
                )
                self.val_steps_buffers[dataset_id].append(model_results)

    def on_validation_epoch_end(self):
        if not self.trainer.sanity_checking:    
            logs = {}
            for dataset_id, val_steps in self.val_steps_buffers.items():
                task_logs = self.net.collect_validation_metrics(
                    task_id=dataset_id,
                    val_steps=val_steps,
                    dataset=self.val_dataloader().dataset.datasets[dataset_id]
                )
                for log_name, log_value in task_logs.items():
                    logs[f"val/ds_id_{dataset_id}.{log_name}"] = log_value
            self.log_dict(logs)

        self.clear_buffers()

    def predict_step(self, batch, batch_idx: int, dataloader_idx: int = None):
        pass

    def train_dataloader(self):
        return self.train_dl

    def val_dataloader(self):
        return self.val_dl


if __name__ == "__main__":
    print("Hello")
    cfg_path = "src/configs/train_configs/dcase_2024/task_14_mtl/mtl_crnn.yaml"
    cfg = OmegaConf.load(cfg_path)
    model = load_class_by_config(cfg.model)
    print(model.train_dataloader().dataset.datasets)
