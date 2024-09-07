import torch
import torch.nn as nn
from models.mn.model import get_model
from src.data.augs import mixstyle
import numpy as np
import torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from hear21passt.base import get_model_passt
from collections import defaultdict
import pandas as pd
import os


class PaSST(nn.Module):

    def __init__(self, augs: dict = {}, *args, **kwargs):
        super().__init__()
        self.augs = augs
        self.passt = get_model_passt(*args, **kwargs)  # input: [B, C, F, T]

    def forward(self, x: torch.tensor = None, *args, **kwargs) -> torch.tensor:
        """
        x: tensor of shape [batch_size, C, T, F]
        """
        x = torch.transpose(x, 2, 3)  # [batch_size, C, F, T]
        y = self.passt(x)[0]  # [batch_size, n_labels]
        return y

    def take_log(self, mels):
       return (mels + 1e-5).log()
    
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
        
        return {
            "x": log_mel_spec,
            "label": torch.stack(batch["label"])
        }

    def calculate_loss(self, input_data, student_model_output, teacher_model_output, batch, weight, *args, **kwargs):
        label = input_data["label"]         # [batch_size]
        if label.shape[0] == 0:
            return torch.tensor(0.0)
        mask_labeled = label >= 0
        loss = F.cross_entropy(student_model_output[mask_labeled], label[mask_labeled])
        self_supervised_loss = F.mse_loss(F.softmax(student_model_output, dim=1), F.softmax(teacher_model_output, dim=1))
        loss += self_supervised_loss * weight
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
        return {
            "pred_logits": weak_pred_logits.cpu(),
            "filename": batch["filename"]
        }
    
    def post_process_predictions(self, predictions, inference_dir, labels, *args, **kwargs):
        predictions_dict = defaultdict(list)

        for batch_pred in predictions:
            for pred_logits, filename in zip(batch_pred["pred_logits"], batch_pred["filename"]):
                predictions_dict["filename"].append(filename)
                for i, label in enumerate(labels):
                    predictions_dict[label].append(pred_logits[i].item())
                    
        save_inference_tsv_path = os.path.join(inference_dir, "predictions.tsv")
        pd.DataFrame.from_dict(predictions_dict).to_csv(save_inference_tsv_path, sep="\t", index=False)


if __name__ == "__main__":
    from src.utils import load_class_by_args
    from omegaconf import OmegaConf
    # model = load_class_by_args()
    cfg = OmegaConf.load("data/experiments/dcase_2024/task_1/passt_tmp/split100/config.yaml")
    model = load_class_by_args(cfg.model.net)
    print("=" * 100)
    x = torch.randn((8, 1, 101, 128))
    model(x)
