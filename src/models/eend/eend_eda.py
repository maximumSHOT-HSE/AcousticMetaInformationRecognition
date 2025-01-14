import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
from src.utils import calculate_number_of_parameters
from src.models.cnn import CNN
import tempfile
import os
from scipy.ndimage import median_filter
import numpy as np
import sed_scores_eval
from sed_scores_eval import collar_based, intersection_based
from src.data.augs import mixup
import json
from omegaconf import OmegaConf
from src.utils import load_class_by_args, load_class_by_config
import argparse
from torchmetrics.audio import PermutationInvariantTraining
from torchmetrics.functional.audio import (
    permutation_invariant_training
)
from src.metrics.der import calculate_diarization_error_rate


class FromCNNFeaturesTransformer(nn.Module):
    
    def __init__(self):
        super().__init__()
        
    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        x: [B, C, T, F]
        """
        x = x.transpose(1, 2)  # [B, T, C, F]
        B = x.shape[0]
        T = x.shape[1]
        return x.reshape(B, T, -1)  # [B, T, C * F]


class EEND_EDA(nn.Module):

    def __init__(
        self,
        features_encoder,
        input_merge_type: str,
        lstm_encoder,
        lstm_decoder,
        
        lambda_diar: float = 0.2,
        lambda_exist: float = 0.2
    ):
        super().__init__()
        self.features_encoder = load_class_by_args(features_encoder)
        self.input_merge_type = input_merge_type
        self.lstm_encoder = load_class_by_args(lstm_encoder)
        self.lstm_decoder = load_class_by_args(lstm_decoder)
        self.attr_linear = nn.Sequential(
            nn.Linear(lstm_decoder.hidden_size, 1),
            nn.Sigmoid()
        )
        
        self.pit_bce = PermutationInvariantTraining(
            torch.nn.functional.binary_cross_entropy,
            mode="speaker-wise",
            eval_func="min"
        )
        
        self.lambda_diar = lambda_diar
        self.lambda_exist = lambda_exist

    def merge_input(self, x: torch.tensor, tcn_bottleneck_features: torch.tensor):
        # x: [B, T, F]
        # tcn_bottleneck_features: [B, T, F']
        if self.input_merge_type == 'cat':
            return torch.cat((x, tcn_bottleneck_features), dim=2)  # [B, T, F + F']
        elif self.input_merge_type == 'enc':
            return x
        elif self.input_merge_type == 'tcn':
            return tcn_bottleneck_features
        else:
            raise ValueError(f"Unrecognized input merge type = {self.input_merge_type}")

    def forward(
        self,
        x: torch.tensor = None,
        tcn_bottleneck_features: torch.tensor = None,
        num_spk: int = None,
        *args, **kwargs
    ) -> torch.tensor:
        """
        x: tensor of shape [batch_size, T, F]. Usually, it is log-mel-spec
        tcn_bottleneck_features: [batch_size, T, F']
        """
        input = self.merge_input(x, tcn_bottleneck_features)  # [B, T, F]

        E = self.features_encoder(input)  # [B, T, F]
        batch_size, _, F = E.shape

        _, (h_n, c_n) = self.lstm_encoder(E)

        assert num_spk is not None
        attr, _ = self.lstm_decoder(
            torch.zeros(batch_size, num_spk + 1, F).to(E),
            (h_n, c_n)
        )  # [B, num_spk + 1, F]
        
        attr_exist_prob = self.attr_linear(attr)  # [B, num_spk + 1, 1]
        attr_exist_prob = attr_exist_prob.squeeze(dim=2)  # [B, num_spk + 1]

        A = attr.transpose(1, 2)[:, :, :-1]  # [B, F, num_spk]
        diarization_matrix = torch.matmul(E, A)  # [B, T, num_spk]
        diarization_matrix = torch.nn.functional.sigmoid(diarization_matrix)        
        diarization_matrix = diarization_matrix.transpose(1, 2)  # [B, num_spk, T]

        return diarization_matrix, attr_exist_prob
    
    def take_log(self, mels):
        return (mels + 1e-5).log()

    def prepare_input_data(self, batch, *args, **kwargs):
        if len(batch["mix_mel_spec"]) == 0:
            return

        mix_duration_sec = torch.stack(batch["mix_duration_sec"])      # [batch_size]

        mel_spec = torch.stack(batch["mix_mel_spec"])              # [batch_size, n_mels, T]
        mel_spec = torch.transpose(mel_spec, 1, 2)                 # [batch_size, T, n_mels]
        mel_spec = mel_spec.unsqueeze(dim=1)                       # [batch_size, 1, T, n_mels]
        log_mel_spec = self.take_log(mel_spec)                     # [batch_size, 1, T, n_mels]

        label = torch.stack(batch["label"])                        # [batch_size, n_spk, T]

        batch_size = label.shape[0]
        
        input_data = {
            "x": log_mel_spec,
            "label": label,
            "num_spk": label.shape[1],
            "mix_duration_sec": mix_duration_sec
        }

        return input_data

    def calculate_loss(self, input_data, student_model_output, teacher_model_output, batch, weight, *args, **kwargs):
        label = input_data["label"]                  # [batch_size, n_spk, T]

        diarization_matrix, attr_exist_prob = student_model_output
        # diarization_matrix: [B, num_spk, T]
        # label: [B, num_spk, T]
        # attr_exist_prob: [B, num_spk + 1]
        attr_exist_label = torch.ones_like(attr_exist_prob)
        attr_exist_label[:, -1] = 0

        assert abs(diarization_matrix.shape[2] - label.shape[2]) <= 1, f"diar = {diarization_matrix.shape} | label = {label.shape}"
        label = torch.nn.functional.interpolate(label, diarization_matrix.shape[2])
        diarization_loss = self.pit_bce(diarization_matrix, label)

        exist_loss = torch.nn.functional.binary_cross_entropy(attr_exist_prob, attr_exist_label)
        
        total_loss = \
            diarization_loss * self.lambda_diar + \
            exist_loss * self.lambda_exist

        return total_loss

    def validate(self, model_output, batch, input_data, *args, **kwargs):
        diarization_matrix, attr_exist_prob = model_output
        label = input_data["label"]
        
        mix_duration_sec = input_data["mix_duration_sec"]
        
        assert abs(diarization_matrix.shape[2] - label.shape[2]) <= 1
        label = torch.nn.functional.interpolate(label, diarization_matrix.shape[2])

        return {
            "diarization_matrix": diarization_matrix,
            "attr_exist_prob": attr_exist_prob,
            "label": label,
            "mix_duration_sec": mix_duration_sec,
        }

    def collect_validation_metrics(self, val_steps, dataset):
        val_datasets_list = dataset.get_parts_datasets_list()
        
        val_datasets_part_names = dataset.get_parts_names()
        logs = {}

        for part_id, part_name in enumerate(val_datasets_part_names):
            sum_step_losses = {
                "SI_SNR": 0,
                "SDR": 0,
                "BCE": 0,
                "DER": 0
            }
            sum_step_sizes = 0
            for val_step in val_steps:                
                val_step_size = len(val_step["label"])

                sum_step_losses["BCE"] += permutation_invariant_training(
                    val_step["diarization_matrix"], val_step["label"],
                    torch.nn.functional.binary_cross_entropy,
                    mode="speaker-wise", eval_func="min"
                )[0].cpu().detach().sum().item()

                sum_step_losses["DER"] += permutation_invariant_training(
                    (val_step["diarization_matrix"] >= 0.5).long(),
                    val_step["label"].long(),
                    calculate_diarization_error_rate,
                    mode="speaker-wise", eval_func="min"
                )[0].cpu().detach().sum().item()

                sum_step_sizes += val_step_size

            for k, v in sum_step_losses.items():
                logs[k] = v / (sum_step_sizes + 1e-9)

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
    model = load_class_by_config(cfg.model)
    print(model)
    batch = next(iter(model.train_dataloader()))
    model.predict_step(batch, 0)
    # model.training_step(batch, 0)
    # model.validation_step(batch, 0)
    # model.on_validation_epoch_end()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
