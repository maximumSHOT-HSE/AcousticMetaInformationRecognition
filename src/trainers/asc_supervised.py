import pytorch_lightning as pl
from src.utils import load_class_by_config, load_class_by_args
from omegaconf import OmegaConf
import os
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler
from src.data.dcase_2024_task_1.dataset import DCASE2024Task1Dataset
from src.data.dcase_2024_task_4.dataset import DCASE2024Task4Dataset
from src.data.dcase_2024_task_4.concat_batch_sampler import ConcatDatasetBatchSampler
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
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score


class AcousticSceneClassificationSupervised(pl.LightningModule):

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.net = load_class_by_args(cfg.net)
        self.train_dl = self.build_dataloader(cfg.train_ds) if "train_ds" in cfg else None
        self.val_dl = self.build_dataloader(cfg.val_ds) if "val_ds" in cfg else None
        self.val_steps = []
        self.label_ids = self.net.label_ids

    def build_dataloader(self, cfg):
        return DataLoader(
            DCASE2024Task1Dataset(cfg=OmegaConf.load(cfg.data_config_path)),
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
        # mels: [batch_size, n_mels, T]
        amp_to_db = AmplitudeToDB(stype="amplitude")
        amp_to_db.amin = 1e-5
        log_mel_spec = amp_to_db(mels).clamp(min=-50, max=80)  # [batch_size, n_mels, T]
        min_log_mel = torch.amin(log_mel_spec, dim=[1, 2], keepdim=True)
        max_log_mel = torch.amax(log_mel_spec, dim=[1, 2], keepdim=True)
        log_mel_spec = (log_mel_spec - min_log_mel) / (max_log_mel - min_log_mel + 1e-9)
        log_mel_spec = log_mel_spec * 2 - 1
        return log_mel_spec

    def training_step(self, batch, batch_indx):
        mel_spec = batch["mel_spec"]                  # [batch_size, n_mels, T_in]
        labels = batch["label"].reshape(-1)           # [batch_size]

        if "spec_aug" in self.cfg.augs and np.random.uniform(0, 1) < self.cfg.augs.spec_aug.p:
            freq_mask_param = int(self.cfg.augs.spec_aug.freq_mask_ratio * mel_spec.shape[1])
            mel_spec = FrequencyMasking(freq_mask_param=freq_mask_param)(mel_spec)

            time_mask_param = int(self.cfg.augs.spec_aug.time_mask_ratio * mel_spec.shape[2])
            mel_spec = TimeMasking(time_mask_param=time_mask_param)(mel_spec)

        log_mel_spec = self.take_log(mel_spec)  # [batch_size, n_mels, T_in]

        pred_logits = self.net(log_mel_spec)  # [batch_size, n_labels]
        
        tot_loss = F.cross_entropy(pred_logits, labels)
        
        self.log("train/tot_loss", tot_loss)
        self.log("train/batch_mean_accuracy", (pred_logits.argmax(dim=1) == labels).float().mean())

        return tot_loss

    def lr_scheduler_step(self, *args, **kwargs):
        self.lr_scheduler.step()

    def validation_step(self, batch, batch_indx):
        mel_spec = batch["mel_spec"]                  # [batch_size, n_mels, T_in]
        labels = batch["label"].reshape(-1)           # [batch_size]
        log_mel_spec = self.take_log(mel_spec)        # [batch_size, n_mels, T_in]

        with torch.no_grad():
            pred_logits = self.net(log_mel_spec)  # [batch_size, n_labels]
        
        samples_loss = F.cross_entropy(pred_logits, labels, reduction="none")
        _, preds = torch.max(pred_logits, dim=1)  # [batch_size]
            
        results = {
            "labels": labels.detach().cpu().reshape(-1),
            "preds": preds.detach().cpu().reshape(-1),
            "losses": samples_loss.detach().cpu().reshape(-1)
        }
        
        self.val_steps.append(results)

    def on_validation_epoch_end(self):
        labels = torch.cat([x["labels"] for x in self.val_steps])
        preds = torch.cat([x["preds"] for x in self.val_steps])
        losses = torch.cat([x["losses"] for x in self.val_steps])
        
        logs = {
            "val/tot_loss": losses.mean().item(),
            "val/tot_accuracy_score": accuracy_score(y_true=labels, y_pred=preds),
            "val/tot_f1_score": f1_score(y_true=labels, y_pred=preds, average="macro"),
            "val/tot_precision_score": precision_score(y_true=labels, y_pred=preds, average="macro"),
            "val/tot_recall_score": recall_score(y_true=labels, y_pred=preds, average="macro")
        }
        
        for i, l in enumerate(self.label_ids):
            y_true = (labels == i).long()
            y_pred = (preds == i).long()

            logs[f"val/{l}.accuracy_score"] = accuracy_score(y_true=y_true, y_pred=y_pred)
            logs[f"val/{l}.f1_score"] = f1_score(y_true=y_true, y_pred=y_pred)
            logs[f"val/{l}.precision_score"] = precision_score(y_true=y_true, y_pred=y_pred)
            logs[f"val/{l}.recall_score"] = recall_score(y_true=y_true, y_pred=y_pred)

        self.log_dict(logs)
        self.val_steps = []

    def predict_step(self, batch, batch_idx: int, dataloader_idx: int = None):
        mel_spec = batch["mel_spec"]                  # [batch_size, n_mels, T_in]
        log_mel_spec = self.take_log(mel_spec)        # [batch_size, n_mels, T_in]
        with torch.no_grad():
            pred_logits = self.net(log_mel_spec)  # [batch_size, n_labels]
            return pred_logits.detach().cpu()

    def train_dataloader(self):
        return self.train_dl

    def val_dataloader(self):
        return self.val_dl
