import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List
from src.utils import calculate_number_of_parameters
from src.models.cnn import CNN
import tempfile
import os
from scipy.ndimage import median_filter
import numpy as np
import json
import argparse
from omegaconf import OmegaConf
from src.utils import load_class_by_args, load_class_by_config
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score
)
from hydra.utils import instantiate
from torchmetrics.audio import PermutationInvariantTraining
from torchmetrics.functional.audio import permutation_invariant_training
from src.metrics.der import calculate_diarization_error_rate


class DiarizationCRNN(nn.Module):

    def __init__(
        self,
        channels: List[int] = None,
        kernel_size: List[int] = None,
        avg_kernel_size: List[List[int]] = None,
        output_dimenstion: int = 10,
        hidden_size: int = None,
        num_layers: int = 2,
        pooling=[],
        input_name: str = None,
    ):
        super().__init__()
        
        self.pool = nn.Sequential(*[nn.AvgPool2d((x, y)) for x, y in pooling])

        self.cnn = CNN(
            n_in_channel=channels[0],
            activation="Relu",
            conv_dropout=0,
            kernel_size=kernel_size,
            nb_filters=channels[1:],
            pooling=avg_kernel_size
        )
        
        self.rnn_input_size = channels[-1]
        self.rnn_hidden_size = channels[-1] if hidden_size is None else hidden_size

        self.rnn = nn.GRU(
            input_size=self.rnn_input_size,
            hidden_size=self.rnn_hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )

        self.fc = nn.Sequential(
            nn.Linear(2 * self.rnn_hidden_size, output_dimenstion)
        )

        self.output_dimenstion = output_dimenstion
        self.input_name = input_name
        
        self.pit_bce = PermutationInvariantTraining(
            torch.nn.functional.binary_cross_entropy,
            mode="speaker-wise",
            eval_func="min"
        )

    def forward(self, x: torch.tensor = None, *args, **kwargs) -> torch.tensor:
        """
        x: tensor of shape [batch_size, C, T, F]
        """

        output = {}
 
        if self.input_name is not None:
            print(kwargs.keys())
            x = kwargs[self.input_name]
 
        x = self.pool(x)
        x = self.cnn(x)["x"]  # [batch_size, C, T, F]
        x = x.mean(dim=-1)  # [batch_size, C, T]
        x = torch.transpose(x, 1, 2)  # [batch_size, T, emb_dim]
        x = self.rnn(x)[0]  # [batch_size, T, F]
        
        strong_pred = self.fc(x)  # [batch_size, T, n_labels] 
        strong_pred = F.sigmoid(strong_pred)
        strong_pred = torch.permute(strong_pred, (0, 2, 1))  # [batch_size, n_labels, T]
        strong_pred = torch.clamp(strong_pred, min=0, max=1)

        output["strong_pred"] = strong_pred

        return output

    def take_log(self, mels):
        return (mels + 1e-5).log()

    def prepare_input_data(self, batch, *args, **kwargs):
        if len(batch["mel_spec"]) == 0:
            return

        mel_spec = torch.stack(batch["mel_spec"])   # [batch_size, n_mels, T]
        mel_spec = torch.transpose(mel_spec, 1, 2)  # [batch_size, T, n_mels]
        mel_spec = mel_spec.unsqueeze(dim=1)        # [batch_size, 1, T, n_mels]
        log_mel_spec = self.take_log(mel_spec)      # [batch_size, 1, T, n_mels]
        
        labels = torch.stack(batch["labels"])         # [batch_size, n_spk, T]

        input_data = {
            "x": log_mel_spec,
            "labels": labels,
            "part_name": batch["part_name"],
        }

        return input_data

    def calculate_loss(self, input_data, student_model_output, batch, *args, **kwargs):
        labels = input_data["labels"]         # [batch_size, n_spk, T]
        pred = student_model_output["strong_pred"]  # [batch_size, n_spk, T]
        labels = F.interpolate(labels.float(), size=pred.shape[-1], mode="nearest").float()
        return self.pit_bce(pred, labels)

    def validate(self, model_output, batch, input_data, *args, **kwargs):
        labels = input_data["labels"].detach().cpu()         # [batch_size, n_spk, T]
        pred = model_output["strong_pred"].detach().cpu()    # [batch_size, n_spk, T]
        labels = F.interpolate(labels.float(), size=pred.shape[-1], mode="nearest").long()

        return {
            "strong_pred": pred,
            "labels": labels,
            "part_name": input_data["part_name"],
            "filename": batch["filename"]
        }

    def collect_validation_metrics(self, val_steps, dataset):
        logs = {}
        for part_name in dataset.get_parts_names():
            sum_der = 0
            sum_step_sizes = 0
            for val_step in val_steps:
                part_name_ids = []
                for i, (val_part_name, val_strong_pred, val_labels) in enumerate(zip(val_step["part_name"], val_step["strong_pred"], val_step["labels"])):
                    if val_part_name == part_name:
                        part_name_ids.append(i)

                sum_step_sizes += len(part_name_ids)
                sum_der += permutation_invariant_training(
                    (val_step["strong_pred"] > 0.5).long()[part_name_ids],
                    val_step["labels"].long()[part_name_ids],
                    calculate_diarization_error_rate,
                    mode="speaker-wise", eval_func="min"
                )[0].cpu().detach().sum().item()
            
            logs[f"DER.{part_name}"] = sum_der / (sum_step_sizes + 1e-9)

        return logs

    def predict(self, model_output, batch, *args, **kwargs):
        return self.validate(model_output=model_output, batch=batch, *args, **kwargs)

    def post_process_predictions(self, dataset_id, dataset, predictions, inference_dir, *args, **kwargs):
        metrics = self.collect_validation_metrics(predictions, dataset)
        metrics_path = os.path.join(inference_dir, f"metrics.{dataset_id}.json")
        with open(metrics_path, "w") as fd:
            json.dump(metrics, fd, indent=2)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser.parse_args()


def main(args):
    cfg = OmegaConf.load(args.config)
    cfg.model["exp_dir"] = os.path.dirname(args.config)
    model = instantiate(cfg.model)
    print(model)
    print(sum(p.numel() for p in model.net.parameters()) / 1e6, "M")
    batch = next(iter(model.train_dataloader()))
    model.training_step(batch, 0)
    model.validation_step(batch, 0)
    model.on_validation_epoch_end()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
    print("OK", flush=True)
