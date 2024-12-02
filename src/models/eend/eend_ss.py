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
from torchmetrics.audio import (
    PermutationInvariantTraining,
    ScaleInvariantSignalNoiseRatio,
    SignalDistortionRatio
)
from torchmetrics.functional.audio import (
    scale_invariant_signal_noise_ratio,
    scale_invariant_signal_distortion_ratio,
    permutation_invariant_training
)

def create_subsampling_layer(conv_params, feature_dim):
    return nn.Sequential(*[
        nn.Sequential(
            nn.Conv1d(in_channels=feature_dim, out_channels=feature_dim, **p),
            nn.BatchNorm1d(num_features=feature_dim),
            nn.ReLU()
        )   
        for p in conv_params
    ])


class EEND_SS(nn.Module):

    def __init__(
        self,
        speech_separation,
        speaker_diarization,
        
        lambda_si_sdr: float = 1.0,
        lambda_diar: float = 0.2,
        lambda_exist: float = 0.2
    ):
        super().__init__()
        self.speech_separation_model = load_class_by_args(speech_separation)
        self.speaker_diarization_model = load_class_by_args(speaker_diarization)
        
        self.pit_si_sdr = PermutationInvariantTraining(
            scale_invariant_signal_distortion_ratio,
            mode="speaker-wise",
            eval_func="max"
        )

        self.pit_bce = PermutationInvariantTraining(
            torch.nn.functional.binary_cross_entropy,
            mode="speaker-wise",
            eval_func="min"
        )

        self.lambda_si_sdr = lambda_si_sdr
        self.lambda_diar = lambda_diar
        self.lambda_exist = lambda_exist

    def forward(self, x: torch.tensor = None, mix_audio: torch.tensor = None, *args, **kwargs) -> torch.tensor:
        """
        x: tensor of shape [batch_size, 1, T, F]. Usually, it is log-mel-spec
        mix_audio: [batch_size, 1, T]
        """
        ss_output, tcn_bottleneck_features = self.speech_separation_model(mix_audio)
        # ss_output: [batch_size, num_spk, T]
        # tcn_bottleneck_features: [batch_size, feature_dim, L]

        assert x.shape[1] == 1
        x = x.squeeze(dim=1)  # [B, T, F]

        num_spk = ss_output.shape[1]

        tcn_bottleneck_features = tcn_bottleneck_features.transpose(1, 2)   # [batch_size, L, feature_dim]

        tcn_bottleneck_features = F.adaptive_avg_pool2d(
            input=tcn_bottleneck_features,
            output_size=(x.shape[-2], tcn_bottleneck_features.shape[-1])
        )

        diarization_matrix, attr_exist_prob = self.speaker_diarization_model(x, tcn_bottleneck_features, num_spk)
        # ss_output: [batch_size, num_spk, T]
        # diarization_matrix: [B, num_spk, T]
        # attr_exist_prob: [B, num_spk + 1]
        return ss_output, diarization_matrix, attr_exist_prob

    def take_log(self, mels):
        return (mels + 1e-5).log()

    def prepare_input_data(self, batch, *args, **kwargs):
        if len(batch["mix_mel_spec"]) == 0:
            return

        mix_audio = torch.stack(batch["mix"])                      # [batch_size, 1, T]
        single_audio = torch.stack(batch["single"])                # [batch_size, n_spk, T]

        mel_spec = torch.stack(batch["mix_mel_spec"])              # [batch_size, n_mels, T]
        mel_spec = torch.transpose(mel_spec, 1, 2)                 # [batch_size, T, n_mels]
        mel_spec = mel_spec.unsqueeze(dim=1)                       # [batch_size, 1, T, n_mels]
        log_mel_spec = self.take_log(mel_spec)                     # [batch_size, 1, T, n_mels]

        label = torch.stack(batch["label"])                        # [batch_size, n_spk, T]

        part_ids = torch.stack(batch["part_id"]).reshape(-1)       # [batch_size]
        batch_size = label.shape[0]
        
        input_data = {
            "x": log_mel_spec,
            "label": label,
            "mix_audio": mix_audio,
            "single_audio": single_audio
        }
        
        return input_data

    def calculate_loss(self, input_data, student_model_output, teacher_model_output, batch, weight, *args, **kwargs):
        single_audio = input_data["single_audio"]   # [batch_size, n_spk, T]
        
        if single_audio.shape[0] == 0:
            return torch.tensor(0.0)
        
        label = input_data["label"]                  # [batch_size, n_spk, T]

        ss_output, diarization_matrix, attr_exist_prob = student_model_output
        # ss_output: [B, num_spk, T]
        # diarization_matrix: [B, num_spk, T]
        # attr_exist_prob: [B, num_spk + 1]
        attr_exist_label = torch.ones_like(attr_exist_prob)
        attr_exist_label[:, -1] = 0

        ss_loss = -self.pit_si_sdr(ss_output, single_audio)

        assert abs(diarization_matrix.shape[2] - label.shape[2]) <= 1
        label = torch.nn.functional.interpolate(label, diarization_matrix.shape[2])
        diarization_loss = self.pit_bce(diarization_matrix, label)

        exist_loss = torch.nn.functional.binary_cross_entropy(attr_exist_prob, attr_exist_label)
        
        total_loss = \
            ss_loss * self.lambda_si_sdr + \
            diarization_loss * self.lambda_diar + \
            exist_loss * self.lambda_exist

        return total_loss

    def calculate_distillation_loss(self, student_model_output, teacher_model_output):
        raise NotImplementedError()

    def validate(self, model_output, batch, input_data, *args, **kwargs):
        ss_output, diarization_matrix, attr_exist_prob = model_output
        label = input_data["label"]
        
        assert abs(diarization_matrix.shape[2] - label.shape[2]) <= 1
        label = torch.nn.functional.interpolate(label, diarization_matrix.shape[2])

        return {
            "part_ids": batch["part_id"],
            "ss_output": ss_output,
            "diarization_matrix": diarization_matrix,
            "attr_exist_prob": attr_exist_prob,
            "single_audio": input_data["single_audio"],
            "label": label
        }

    def collect_validation_metrics(self, val_steps, dataset):
        val_datasets_list = dataset.get_parts_datasets_list()
        
        val_datasets_part_names = dataset.get_parts_names()
        logs = {}

        for part_id, part_name in enumerate(val_datasets_part_names):
            sum_step_losses = {
                "SI_SNR": 0,
                "SDR": 0,
                "BCE": 0
            }
            sum_step_sizes = 0
            for val_step in val_steps:
                val_step_size = len(val_step["ss_output"])

                sum_step_losses["SI_SNR"] += permutation_invariant_training(
                    val_step["ss_output"], val_step["single_audio"],
                    scale_invariant_signal_noise_ratio,
                    mode="speaker-wise", eval_func="max"
                )[0].cpu().detach().sum().item() 

                sum_step_losses["SDR"] += permutation_invariant_training(
                    val_step["ss_output"], val_step["single_audio"],
                    scale_invariant_signal_distortion_ratio,
                    mode="speaker-wise", eval_func="max"
                )[0].cpu().detach().sum().item()

                sum_step_losses["BCE"] += permutation_invariant_training(
                    val_step["diarization_matrix"], val_step["label"],
                    torch.nn.functional.binary_cross_entropy,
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
    model.training_step(batch, 0)
    model.validation_step(batch, 0)
    model.on_validation_epoch_end()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
