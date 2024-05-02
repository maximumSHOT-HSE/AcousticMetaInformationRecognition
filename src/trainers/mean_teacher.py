import pytorch_lightning as pl
from src.utils import load_class_by_config, load_class_by_args
from omegaconf import OmegaConf
import os
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler
from src.data.dcase_2024_task_4.dataset import DCASE2024Task4Dataset
from src.data.dcase_2024_task_4.concat_batch_sampler import ConcatDatasetBatchSampler
from src.data.dcase_2024_task_4.collators import pad_to_max_len_collate_fn
from torch.optim import AdamW
import numpy as np
import torch
from torchaudio.transforms import AmplitudeToDB
import torch.nn.functional as F
from copy import deepcopy
from torchmetrics.classification import BinaryF1Score


class MeanTeacher(pl.LightningModule):
    """
    Mean-Teacher based on https://github.com/DCASE-REPO/DESED_task/blob/master/recipes/dcase2023_task4_baseline/local/sed_trainer.py
    """
    
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.net = load_class_by_config(cfg.net)
        self.teacher_net = deepcopy(self.net)
        self.train_dl = self.build_train_dataloader(cfg.train_ds) if "train_ds" in cfg else None
        self.val_dl = self.build_val_dataloader(cfg.val_ds) if "val_ds" in cfg else None
        self.val_steps = []

    def build_train_dataloader(self, cfg):
        data_cfg = OmegaConf.load(cfg.data_config_path)
        datasets_dict = {
            part_name: DCASE2024Task4Dataset(params, data_cfg.label_name_to_id, out_n_frames_scale=cfg.out_n_frames_scale)
            for part_name, params in data_cfg.parts.items()
        }
        self.train_datasets_list = [datasets_dict[part.name] for part in cfg.batch_parts]
        self.train_batch_sizes = [part.batch_size for part in cfg.batch_parts]
        datasets_samplers = [RandomSampler(ds) for ds in self.train_datasets_list]
        return DataLoader(
            ConcatDataset(self.train_datasets_list),
            batch_sampler=ConcatDatasetBatchSampler(datasets_samplers, self.train_batch_sizes),
            collate_fn=pad_to_max_len_collate_fn,
            **cfg.dataloader
        )

    def build_val_dataloader(self, cfg):
        data_cfg = OmegaConf.load(cfg.data_config_path)
        self.val_datasets_list = []
        self.val_datasets_part_names = []
        for i, (part_name, params) in enumerate(data_cfg.parts.items()):
            self.val_datasets_list.append(
                DCASE2024Task4Dataset(
                    params,
                    data_cfg.label_name_to_id,
                    out_n_frames_scale=cfg.out_n_frames_scale,
                    id=i
                )
            )
            self.val_datasets_part_names.append(part_name)
        return DataLoader(
            ConcatDataset(self.val_datasets_list),
            collate_fn=pad_to_max_len_collate_fn,
            **cfg.dataloader
        )

    def configure_optimizers(self):
        optimizer = load_class_by_args(self.cfg.optimizer, add_args={"params": self.net.parameters()})
        lr_scheduler = load_class_by_args(self.cfg.lr_scheduler, add_args={"optimizer": optimizer})
        opts = {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": lr_scheduler,
                "interval": "step"
            }
        }
        return opts

    def on_train_start(self) -> None:
        print("on_train_start")

    def take_log(self, mels):
        amp_to_db = AmplitudeToDB(stype="amplitude")
        amp_to_db.amin = 1e-5
        return amp_to_db(mels).clamp(min=-50, max=80) / 130  # 80 - (-50) = 130

    def training_step(self, batch, batch_indx):
        # print("training_step")

        mel_spec, lens, labels = batch
        # mel_spec: [batch_size, n_mels, T_in]
        # lens: [batch_size]
        # labels: [batch_size, n_labels, T_out]
        batch_size = mel_spec.shape[0]
        
        synth_start, weak_start, unlabel_start = [0] + np.cumsum(self.train_batch_sizes)[:-1].tolist()
        
        synth_mask = torch.zeros(batch_size).to(mel_spec).bool()
        weak_mask = torch.zeros(batch_size).to(mel_spec).bool()
        unlabel_mask = torch.zeros(batch_size).to(mel_spec).bool()
        
        synth_mask[synth_start: weak_start] = 1
        weak_mask[weak_start: unlabel_start] = 1
        unlabel_mask[unlabel_start:] = 1

        labels_weak = labels[weak_mask][:, :, 0]  # [batch_size, n_labels]
        labels_strong = labels[synth_mask]        # [batch_size, n_labels, T_out]
        
        log_mel_spec = self.take_log(mel_spec)
        
        student_pred_strong, student_pred_weak = self.net(log_mel_spec, lens)
        # strong: [batch_size, n_labels, T]
        # weak: [batch_size, n_labels]

        student_strong_loss = F.binary_cross_entropy(input=student_pred_strong[synth_mask], target=labels_strong)
        student_weak_loss = F.binary_cross_entropy(input=student_pred_weak[weak_mask], target=labels_weak)

        supervised_loss = student_strong_loss + student_weak_loss
        
        with torch.no_grad():
            teacher_pred_strong, teacher_pred_weak = self.teacher_net(log_mel_spec, lens)
            teacher_strong_loss = F.binary_cross_entropy(input=teacher_pred_strong[synth_mask], target=labels_strong)
            teacher_weak_loss = F.binary_cross_entropy(input=teacher_pred_weak[weak_mask], target=labels_weak)
            
        self_supervised_strong_loss = F.mse_loss(input=student_pred_strong, target=teacher_pred_strong)
        self_supervised_weak_loss = F.mse_loss(input=student_pred_weak, target=teacher_pred_weak)
        
        self_supervised_loss = self_supervised_strong_loss + self_supervised_weak_loss
        
        weight = 1  # TODO: make weight be depended on the number of training steps
        
        tot_loss = supervised_loss + self_supervised_loss * weight
        
        self.log("train/student/strong_loss", student_strong_loss)
        self.log("train/student/weak_loss", student_weak_loss)
        self.log("train/supervised_loss", supervised_loss)
        
        self.log("train/teacher/strong_loss", teacher_strong_loss)
        self.log("train/teacher/weak_loss", teacher_weak_loss)
        
        self.log("train/self_supervised_strong_loss", self_supervised_strong_loss)
        self.log("train/self_supervised_weak_loss", self_supervised_weak_loss)
        self.log("train/self_supervised_loss", self_supervised_loss)
        
        self.log("train/tot_loss", tot_loss)

        return tot_loss

    def update_ema(self, alpha, model, ema_model):
        for model_params, ema_params in zip(model.parameters(), ema_model.parameters()):
            ema_params.data.mul_(alpha).add_(model_params.data, alpha=1 - alpha)

    def on_before_zero_grad(self, *args, **kwargs):
        self.update_ema(
            self.cfg.ema_factor,
            self.net,
            self.teacher_net,
        )

    def validation_step(self, batch, batch_indx):
        mel_spec, lens, labels, ids = batch
        log_mel_spec = self.take_log(mel_spec)  
        with torch.no_grad():
            student_pred_strong, _ = self.net(log_mel_spec, lens)   
            # strong: [batch_size, n_labels, T]
            student_strong_loss = F.binary_cross_entropy(input=student_pred_strong, target=labels, reduction="none").detach().cpu()
            student_strong_loss = student_strong_loss.mean(dim=2).mean(dim=1)
            # loss: [batch_size]

            teacher_pred_strong, _ = self.teacher_net(log_mel_spec, lens)
            teacher_strong_loss = F.binary_cross_entropy(input=teacher_pred_strong, target=labels, reduction="none").detach().cpu()
            teacher_strong_loss = teacher_strong_loss.mean(dim=2).mean(dim=1)

            val_step_result = {
                "val/student/strong_loss": student_strong_loss,
                "val/student/strong_f1_score": BinaryF1Score(multidim_average='samplewise')(
                    preds=student_pred_strong,
                    target=labels
                ),
                "val/teacher/strong_loss": teacher_strong_loss,
                "val/teacher/strong_f1_score": BinaryF1Score(multidim_average='samplewise')(
                    preds=teacher_pred_strong,
                    target=labels
                ),
                "ids": torch.tensor(ids).long()
            }

            self.val_steps.append(val_step_result)

    def on_validation_epoch_end(self):
        val_epoch_result = {}
        if len(self.val_steps) > 0:
            for metric_name in self.val_steps[0].keys():
                if metric_name == "ids":
                    continue
                for i in range(-1, len(self.val_datasets_list)):
                    part_name = "all" if i == -1 else self.val_datasets_part_names[i]
                    batch_values = [
                        x[metric_name][(x["ids"] == i) | (i == -1)].reshape(-1)  # [batch_size']
                        for x in self.val_steps
                    ]
                    # print("=" * 20)
                    # print("part_name", part_name, "metric_name", metric_name)
                    # for x in self.val_steps:
                        # print("ids", x["ids"])
                    # for x in batch_values:
                        # print(x.sum(), x.shape)
                    # print("=" * 20)
                    val_epoch_result[f"{metric_name}/{part_name}"] = sum(
                        x.sum() for x in batch_values
                    ) / sum(x.shape[0] for x in batch_values)
        self.log_dict(val_epoch_result)
        self.val_steps = []

    def predict_step(self, batch, batch_idx: int, dataloader_idx: int = None):
        mel_spec, lens, labels, ids = batch
        log_mel_spec = self.take_log(mel_spec)  
        with torch.no_grad():
            teacher_pred_strong, _ = self.teacher_net(log_mel_spec, lens)  # [batch_size, n_label, T]
        return teacher_pred_strong, lens

    def train_dataloader(self):
        return self.train_dl

    def val_dataloader(self):
        return self.val_dl
