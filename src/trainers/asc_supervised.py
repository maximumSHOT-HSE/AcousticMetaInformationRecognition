import pytorch_lightning as pl
from src.utils import load_class_by_args
from omegaconf import OmegaConf
import os
from torch.utils.data import DataLoader
from src.data.dcase_2024_task_1.dataset import DCASE2024Task1Dataset
import numpy as np
import torch
import torch.nn.functional as F
from copy import deepcopy
import sed_scores_eval
import tempfile
from src.data.augs import mixstyle
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from src.data.dcase_2024_task_4.collators import pad_to_max_len_collate_fn
from torchaudio.transforms import AmplitudeToDB


class AcousticSceneClassificationSupervised(pl.LightningModule):

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.features_extractor = load_class_by_args(cfg.features_extractor)
        self.net = load_class_by_args(cfg.net)
        self.train_dl = self.build_dataloader(cfg.train_ds) if "train_ds" in cfg else None
        self.val_dl = self.build_dataloader(cfg.val_ds) if "val_ds" in cfg else None
        self.val_steps = []
        self.label_ids = cfg.label_ids

    def build_dataloader(self, cfg):
        return DataLoader(
            DCASE2024Task1Dataset(
                features_extractor=self.features_extractor,
                dataset_id=0,
                data_config_path=cfg.data_config_path
            ),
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
        return (mels + 1e-5).log()

    def training_step(self, batch, batch_indx):
        mel_spec = torch.stack(batch["mel_spec"])                  # [batch_size, n_mels, T_in]
        labels = torch.stack(batch["label"]).reshape(-1)           # [batch_size]

        log_mel_spec = self.take_log(mel_spec)  # [batch_size, n_mels, T_in]

        if "augs" in self.cfg and "mixstyle" in self.cfg.augs and np.random.uniform(0, 1) < self.cfg.augs.mixstyle.p:
            log_mel_spec = mixstyle(
                log_mel_spec,
                alpha=self.cfg.augs.mixstyle.alpha,
                eps=self.cfg.augs.mixstyle.eps
            )

        log_mel_spec = torch.transpose(log_mel_spec, 1, 2)  # [batch_size, T, n_mels]
        log_mel_spec = log_mel_spec.unsqueeze(dim=1)  # [batch_size, 1, T, n_mels]

        pred_logits = self.net(log_mel_spec)  # [batch_size, n_labels]
        
        tot_loss = F.cross_entropy(pred_logits, labels)
        
        self.log("train/tot_loss", tot_loss)
        self.log("train/batch_mean_accuracy", (pred_logits.argmax(dim=1) == labels).float().mean())

        return tot_loss

    def lr_scheduler_step(self, *args, **kwargs):
        self.lr_scheduler.step()

    def validation_step(self, batch, batch_indx):
        mel_spec = torch.stack(batch["mel_spec"])                  # [batch_size, n_mels, T_in]
        labels = torch.stack(batch["label"]).reshape(-1)           # [batch_size]
        
        log_mel_spec = self.take_log(mel_spec)        # [batch_size, n_mels, T_in]
        log_mel_spec = torch.transpose(log_mel_spec, 1, 2)  # [batch_size, T, n_mels]
        log_mel_spec = log_mel_spec.unsqueeze(dim=1)  # [batch_size, 1, T, n_mels]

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
            "val/ds_id_0.tot_loss": losses.mean().item(),
            "val/ds_id_0.tot_accuracy_score": accuracy_score(y_true=labels, y_pred=preds),
            "val/ds_id_0.tot_f1_score": f1_score(y_true=labels, y_pred=preds, average="macro"),
            "val/ds_id_0.tot_precision_score": precision_score(y_true=labels, y_pred=preds, average="macro"),
            "val/ds_id_0.tot_recall_score": recall_score(y_true=labels, y_pred=preds, average="macro")
        }
        
        # for i, l in enumerate(self.label_ids):
        #     y_true = (labels == i).long()
        #     y_pred = (preds == i).long()

        #     logs[f"val/{l}.accuracy_score"] = accuracy_score(y_true=y_true, y_pred=y_pred)
        #     logs[f"val/{l}.f1_score"] = f1_score(y_true=y_true, y_pred=y_pred)
        #     logs[f"val/{l}.precision_score"] = precision_score(y_true=y_true, y_pred=y_pred)
        #     logs[f"val/{l}.recall_score"] = recall_score(y_true=y_true, y_pred=y_pred)

        self.log_dict(logs)

        self.val_steps = []

    def predict_step(self, batch, batch_idx: int, dataloader_idx: int = None):
        pass

    def train_dataloader(self):
        return self.train_dl

    def val_dataloader(self):
        return self.val_dl
