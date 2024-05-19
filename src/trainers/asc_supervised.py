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


class AcousticSceneClassificationSupervised(pl.LightningModule):

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.net = load_class_by_args(cfg.net)
        self.train_dl = self.build_dataloader(cfg.train_ds) if "train_ds" in cfg else None
        self.val_dl = self.build_dataloader(cfg.val_ds) if "val_ds" in cfg else None
        self.val_steps = []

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
        labels = batch["label"]                       # [batch_size]

        print("D1", mel_spec.shape, labels.shape)

        if "spec_aug" in self.cfg.augs and np.random.uniform(0, 1) < self.cfg.augs.spec_aug.p:
            freq_mask_param = int(self.cfg.augs.spec_aug.freq_mask_ratio * mel_spec.shape[1])
            mel_spec = FrequencyMasking(freq_mask_param=freq_mask_param)(mel_spec)

            time_mask_param = int(self.cfg.augs.spec_aug.time_mask_ratio * mel_spec.shape[2])
            mel_spec = TimeMasking(time_mask_param=time_mask_param)(mel_spec)

        log_mel_spec = self.take_log(mel_spec)  # [batch_size, n_mels, T_in]
        # batch_size = labels.shape[0]

        pred_logits = self.net(log_mel_spec)
        
        print("D2", pred_logits.shape)
        
        tot_loss = 0
        
        return tot_loss

    def lr_scheduler_step(self, *args, **kwargs):
        self.lr_scheduler.step()

    def validation_step(self, batch, batch_indx):
        pass

    def on_validation_epoch_end(self):
        pass

    def predict_step(self, batch, batch_idx: int, dataloader_idx: int = None):
        pass

    def train_dataloader(self):
        return self.train_dl

    def val_dataloader(self):
        return self.val_dl
