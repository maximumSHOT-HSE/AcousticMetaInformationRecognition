from src.models.mel import AugmentMelSTFT
import torch.nn as nn
from src.utils import load_class_by_config
import torch
import torch.nn.functional as F
from src.utils import calculate_number_of_parameters
import numpy as np
from src.data.augs import mixstyle
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from collections import defaultdict
import os
import pandas as pd


def initialize_weights(m):
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode="fan_out")
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, 0, 0.01)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class CPMobileBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        exp_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=self.config.in_channels,
                out_channels=self.config.exp_channels,
                kernel_size=self.config.exp_conv.kernel_size,
                stride=self.config.exp_conv.stride,
                bias=False
            ),
            nn.BatchNorm2d(self.config.exp_channels),
            nn.ReLU()
        )
        
        depth_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=self.config.exp_channels,
                out_channels=self.config.exp_channels,
                kernel_size=self.config.depth_conv.kernel_size,
                stride=self.config.depth_conv.stride,
                padding=self.config.depth_conv.padding,
                groups=self.config.exp_channels,
                bias=False
            ),
            nn.BatchNorm2d(self.config.exp_channels),
            nn.ReLU()
        )
        
        proj_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=self.config.exp_channels,
                out_channels=self.config.out_channels,
                kernel_size=self.config.proj_conv.kernel_size,
                stride=self.config.proj_conv.stride,
                bias=False
            ),
            nn.BatchNorm2d(self.config.out_channels),
            nn.ReLU()
        )

        self.after_block_activation = nn.ReLU()

        if "shortcut" in self.config:
            self.use_shortcut = True
            if self.config.shortcut.type == "id":
                self.shortcut = nn.Identity()
            elif self.config.shortcut.type == "avg":
                self.shortcut = nn.AvgPool2d(
                    kernel_size=self.config.shortcut.kernel_size,
                    stride=tuple(self.config.shortcut.stride),
                    padding=self.config.shortcut.padding
                )
            else:
                raise AttributeError(f"Can not recognize shortcut type. Found = {self.config.shortcut.type}")
        else:
            self.use_shortcut = False

        self.block = nn.Sequential(
            exp_conv,
            depth_conv,
            proj_conv
        )

    def forward(self, x):
        if self.use_shortcut:
            x = self.block(x) + self.shortcut(x)
        else:
            x = self.block(x)
        x = self.after_block_activation(x)
        return x


class CPMobileEncoder(nn.Module):
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.blocks = nn.ModuleList([
            load_class_by_config(block_config)
            for block_config in self.config.blocks
        ])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class CPMobile(nn.Module):

    def __init__(
        self,
        subsampling,
        encoder,
        head,
        augs: dict = {}
    ):
        super().__init__()
        self.subsampling = load_class_by_config(subsampling)
        self.encoder = load_class_by_config(encoder)
        self.head = load_class_by_config(head)

        self.train_steps = []
        self.validation_steps = []

        self.apply(initialize_weights)
        
        self.augs = augs

    def forward(self, log_mel_spec, *args, **kwargs):
        # log_mel_spec: [batch_size, C, T, F]
        x = self.subsampling(log_mel_spec)
        x = self.encoder(x)
        x = self.head(x)
        return x

    def take_log(self, mels):
       return (mels + 1e-5).log()
    
    # def take_log(self, mels):
    #     # mels: [batch_size, n_mels, T]
    #     log_mel_spec = (mels + 1e-5).log()
    #     return log_mel_spec / 10
    #     # min_log_mel = torch.amin(log_mel_spec, dim=[-1, -2], keepdim=True)
    #     # max_log_mel = torch.amax(log_mel_spec, dim=[-1, -2], keepdim=True)
    #     # log_mel_spec = (log_mel_spec - min_log_mel) / (max_log_mel - min_log_mel + 1e-9)
    #     # log_mel_spec = log_mel_spec * 2 - 1
    #     # return log_mel_spec

    def prepare_input_data(self, batch, *args, **kwargs):
        if len(batch["mel_spec"]) == 0:
            return

        mel_spec = torch.stack(batch["mel_spec"])   # [batch_size, n_mels, T]
        log_mel_spec = self.take_log(mel_spec)      # [batch_size, n_mels, T]

        if self.training and "mixstyle" in self.augs and np.random.uniform(0, 1) < self.augs.mixstyle.p:
            log_mel_spec = mixstyle(
                log_mel_spec,
                alpha=self.augs.mixstyle.alpha,
                eps=self.augs.mixstyle.eps
            )
            
        log_mel_spec = torch.transpose(log_mel_spec, 1, 2)  # [batch_size, T, n_mels]
        log_mel_spec = log_mel_spec.unsqueeze(dim=1)        # [batch_size, 1, T, n_mels]
        
        log_mel_spec = log_mel_spec.to(dtype=next(self.parameters()).dtype)
        
        return {
            "x": log_mel_spec,
            "label": torch.stack(batch["label"])
        }

    def calculate_loss(
        self,
        input_data,
        student_model_output,
        teacher_model_output,
        distillation_model_output,
        batch,
        weight,
        distillation_weight,
        *args, **kwargs
    ):
        label = input_data["label"]         # [batch_size]
        if label.shape[0] == 0:
            return torch.tensor(0.0)
        if distillation_model_output is None:
            mask_labeled = label >= 0
            # print(mask_labeled.float().mean())
            loss = F.cross_entropy(student_model_output[mask_labeled], label[mask_labeled])
            # print("DEBUG", student_model_output.shape)
            self_supervised_loss = F.mse_loss(F.softmax(student_model_output, dim=1), F.softmax(teacher_model_output, dim=1))
            # print("DEBUG", self_supervised_loss)
            loss += self_supervised_loss * weight
            return loss
        else:
            loss = F.mse_loss(F.softmax(student_model_output, dim=1), F.softmax(distillation_model_output, dim=1)) * distillation_weight
            return loss

    def calculate_distillation_loss(self, student_model_output, teacher_model_output):
        student_weak_pred = student_model_output
        teacher_weak_pred  = teacher_model_output
        return F.mse_loss(input=F.softmax(student_weak_pred, dim=-1), target=F.softmax(teacher_weak_pred, dim=-1))

    def validate(self, model_output, batch, *args, **kwargs):
        label = torch.stack(batch["label"])         # [batch_size]
        weak_pred_logits = model_output  # [batch_size, n_labels]
        samples_loss = F.cross_entropy(weak_pred_logits, label, reduction="none")
        _, preds = torch.max(weak_pred_logits, dim=1)  # [batch_size]
        return {
            "labels": label.detach().cpu().reshape(-1),
            "preds": preds.detach().cpu().reshape(-1),
            "losses": samples_loss.detach().cpu().reshape(-1)
        }

    def collect_validation_metrics(self, val_steps, *args, **kwargs):
        labels = torch.cat([x["labels"] for x in val_steps])
        preds = torch.cat([x["preds"] for x in val_steps])
        losses = torch.cat([x["losses"] for x in val_steps])
        
        logs = {
            "tot_loss": losses.mean().item(),
            "tot_accuracy_score": accuracy_score(y_true=labels, y_pred=preds),
            "tot_f1_score": f1_score(y_true=labels, y_pred=preds, average="macro"),
            "tot_precision_score": precision_score(y_true=labels, y_pred=preds, average="macro"),
            "tot_recall_score": recall_score(y_true=labels, y_pred=preds, average="macro")
        }
        
        return logs

    def predict(self, model_output, batch, *args, **kwargs):
        weak_pred_logits = model_output                       # [batch_size, n_labels]
        weak_pred_probs = F.softmax(weak_pred_logits, dim=1)  # [batch_size, n_labels]
        return {
            "pred_probs": weak_pred_probs.cpu(),
            "filename": batch["filename"]
        }

    def post_process_predictions(self, predictions, inference_dir, labels, *args, **kwargs):
        predictions_dict = defaultdict(list)

        for batch_pred in predictions:
            for pred_prob, filename in zip(batch_pred["pred_probs"], batch_pred["filename"]):
                predictions_dict["filename"].append(filename)
                for i, label in enumerate(labels):
                    predictions_dict[label].append(pred_prob[i].item())
                    
        save_inference_tsv_path = os.path.join(inference_dir, "predictions.tsv")
        pd.DataFrame.from_dict(predictions_dict).to_csv(save_inference_tsv_path, sep="\t", index=False)
