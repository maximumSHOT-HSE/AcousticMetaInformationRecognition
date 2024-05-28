import pytorch_lightning as pl
from src.utils import load_class_by_config, load_class_by_args
from omegaconf import OmegaConf
import os
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler
from src.data.dcase_2024_task_4.dataset import DCASE2024Task4Dataset
from src.data.concat_batch_sampler import ConcatDatasetBatchSampler
from src.data.dcase_2024_task_4.collators import pad_to_max_len_collate_fn
from torch.optim import AdamW
import numpy as np
import torch
from torchaudio.transforms import AmplitudeToDB, FrequencyMasking, TimeMasking
import torch.nn.functional as F
from copy import deepcopy
from torchmetrics.classification import BinaryF1Score
import sed_scores_eval
import tempfile
from sed_scores_eval import collar_based, intersection_based
from scipy.ndimage import median_filter
from src.data.augs import mixup
from time import time


class MeanTeacher(pl.LightningModule):
    """
    Mean-Teacher based on https://github.com/DCASE-REPO/DESED_task/blob/master/recipes/dcase2023_task4_baseline/local/sed_trainer.py
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.features_extractor = load_class_by_args(cfg.features_extractor)
        self.net = load_class_by_args(cfg.net)
        self.teacher_net = deepcopy(self.net)
        self.train_dl = self.build_dataloader(cfg.train_ds) if "train_ds" in cfg else None
        self.val_dl = self.build_dataloader(cfg.val_ds) if "val_ds" in cfg else None
        self.val_steps = []
        self.self_sup_weight_scheduler = load_class_by_args(cfg.self_sup_weight_scheduler)

    def build_dataloader(self, cfg):
        dataset=load_class_by_args(cfg.dataset, add_args={
            "features_extractor": self.features_extractor,
            "dataset_id": 0
        })
        return DataLoader(
            dataset=dataset,
            sampler=dataset.get_random_sampler() if cfg.use_custom_sampler else None,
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
        mel_spec = torch.stack(batch["mel_spec"])                  # [batch_size, n_mels, T_in]
        labels = torch.stack(batch["label"])                       # [batch_size, n_labels, T_out]
        part_ids = torch.stack(batch["part_id"]).reshape(-1)       # [batch_size]

        log_mel_spec = self.take_log(mel_spec)  # [batch_size, n_mels, T_in]
        log_mel_spec = torch.transpose(log_mel_spec, 1, 2)  # [batch_size, T_in, n_mels]
        log_mel_spec = log_mel_spec.unsqueeze(dim=1)  # [batch_size, 1, T_in, n_mels]
        
        batch_size = labels.shape[0]

        part_name_to_mask = {
            train_batch_part.name: part_ids == part_id
            for part_id, train_batch_part in enumerate(self.cfg.train_ds.dataset.batch_parts)
        }

        if "mixup" in self.cfg.augs and np.random.uniform(0, 1) < self.cfg.augs.mixup.p:
            for part_names in self.cfg.augs.mixup.parts:
                mixup_mask = torch.zeros(batch_size).to(mel_spec.device).bool()
                for part_name in part_names:
                    mixup_mask |= part_name_to_mask[part_name]

                log_mel_spec[mixup_mask], labels[mixup_mask] = mixup(
                    [log_mel_spec[mixup_mask], labels[mixup_mask]],
                    coef=self.cfg.augs.mixup.coef
                )

        strong_mask = torch.zeros(batch_size).to(mel_spec.device).bool()
        weak_mask = torch.zeros(batch_size).to(mel_spec.device).bool()
        for part_name, mask in part_name_to_mask.items():
            if "strong" in part_name:
                strong_mask |= mask
            if "weak" in part_name:
                weak_mask |= mask

        labels_weak = labels[weak_mask][:, :, 0]  # [batch_size, n_labels]
        labels_strong = labels[strong_mask]        # [batch_size, n_labels, T_out]

        student_pred_strong, student_pred_weak = self.net(log_mel_spec)
        # strong: [batch_size, n_labels, T]
        # weak: [batch_size, n_labels]
   
        student_strong_loss = F.binary_cross_entropy(input=student_pred_strong[strong_mask], target=labels_strong) if labels_strong.shape[0] > 0 else torch.tensor(0.0)
        student_weak_loss = F.binary_cross_entropy(input=student_pred_weak[weak_mask], target=labels_weak) if labels_weak.shape[0] > 0 else torch.tensor(0.0)
        student_supervised_loss = student_strong_loss + student_weak_loss

        with torch.no_grad():
            teacher_pred_strong, teacher_pred_weak = self.teacher_net(log_mel_spec)
            teacher_strong_loss = F.binary_cross_entropy(input=teacher_pred_strong[strong_mask], target=labels_strong) if labels_strong.shape[0] > 0 else torch.tensor(0.0)
            teacher_weak_loss = F.binary_cross_entropy(input=teacher_pred_weak[weak_mask], target=labels_weak) if labels_weak.shape[0] > 0 else torch.tensor(0.0)
            teacher_supervised_loss = teacher_strong_loss + teacher_weak_loss

        self_supervised_strong_loss = F.mse_loss(input=student_pred_strong, target=teacher_pred_strong)
        self_supervised_weak_loss = F.mse_loss(input=student_pred_weak, target=teacher_pred_weak)
        self_supervised_loss = self_supervised_strong_loss + self_supervised_weak_loss
        
        weight = self.self_sup_weight_scheduler._get_lr()
        tot_loss = student_supervised_loss + self_supervised_loss * weight

        self.log("train/self_sup_weight", weight)
        self.log("train/student/strong_loss", student_strong_loss)
        self.log("train/student/weak_loss", student_weak_loss)
        self.log("train/teacher/strong_loss", teacher_strong_loss)
        self.log("train/teacher/weak_loss", teacher_weak_loss)
        self.log("train/teacher/supervised_loss", teacher_supervised_loss)
        self.log("train/student_supervised_loss", student_supervised_loss)
        self.log("train/self_supervised_strong_loss", self_supervised_strong_loss)
        self.log("train/self_supervised_weak_loss", self_supervised_weak_loss)
        self.log("train/self_supervised_loss", self_supervised_loss)
        self.log("train/tot_loss", tot_loss)

        return tot_loss

    def lr_scheduler_step(self, *args, **kwargs):
        self.lr_scheduler.step()
        self.self_sup_weight_scheduler.step()

    def update_ema(self, alpha, global_step, model, ema_model):
        alpha = min(1 - 1 / (global_step + 1), alpha)
        for model_params, ema_params in zip(model.parameters(), ema_model.parameters()):
            ema_params.data.mul_(alpha).add_(model_params.data, alpha=1 - alpha)

    def on_before_zero_grad(self, *args, **kwargs):
        self.update_ema(
            self.cfg.ema_factor,
            self.self_sup_weight_scheduler.get_step_num(),
            self.net,
            self.teacher_net,
        )

    def validation_step(self, batch, batch_indx):
        mel_spec = torch.stack(batch["mel_spec"])                  # [batch_size, n_mels, T_in]
        labels = torch.stack(batch["label"])                       # [batch_size, n_labels, T_out]

        log_mel_spec = self.take_log(mel_spec)  # [batch_size, n_mels, T_in]
        log_mel_spec = torch.transpose(log_mel_spec, 1, 2)  # [batch_size, T_in, n_mels]
        log_mel_spec = log_mel_spec.unsqueeze(dim=1)  # [batch_size, 1, T_in, n_mels]
        
        with torch.no_grad():
            model_output = self.teacher_net(log_mel_spec)  # [batch_size, n_labels, T]
            model_results = self.teacher_net.validate(
                model_output=model_output,
                label=labels,
                batch=batch
            )

            self.val_steps.append(model_results)

    def on_validation_epoch_end(self):
        val_epoch_result = {}

        start_time = time()

        if not self.trainer.sanity_checking:
            val_epoch_result = self.teacher_net.collect_validation_metrics(
                val_steps=self.val_steps,
                dataset=self.val_dataloader().dataset
            )

        end_time = time()
        val_epoch_duration = end_time - start_time
        val_epoch_result["val_epoch_duration"] = val_epoch_duration

        self.log_dict(val_epoch_result)
        self.val_steps = []

    def predict_step(self, batch, batch_idx: int, dataloader_idx: int = None):
        pass

    def train_dataloader(self):
        return self.train_dl

    def val_dataloader(self):
        return self.val_dl
