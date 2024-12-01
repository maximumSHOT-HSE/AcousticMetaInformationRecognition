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
import argparse
from src.utils import load_class_by_config
from omegaconf import OmegaConf
import torchaudio
import matplotlib.pyplot as plt


class ConvTasSpeechSeparation(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.pit = PermutationInvariantTraining(
            scale_invariant_signal_noise_ratio,
            mode="speaker-wise",
            eval_func="max"
        )

    def forward(self, x, *args, **kwargs) -> torch.tensor:
        # x: [batch_size, n_spk, T]
        output, tcn_bottleneck_features = x
        return output

    def prepare_input_data(self, batch, *args, **kwargs):
        if len(batch["mix"]) == 0:
            return

        mix = torch.stack(batch["mix"])        # [batch_size, 1, T]
        single = torch.stack(batch["single"])  # [batch_size, n_spk, T]

        input_data = {
            "x": mix,        # [batch_size, 1, T]
            "single": single  # [batch_size, n_spk, T]
        }

        return input_data

    def calculate_loss(self, input_data, student_model_output, teacher_model_output, batch, weight, *args, **kwargs):
        single = input_data["single"]   # [batch_size, n_spk, T]
        return -self.pit(student_model_output, single)  # NB: minus (we want to maximize loss)

    def validate(self, model_output, batch, input_data, *args, **kwargs):
        return {
            "part_ids": batch["part_id"],
            "preds": model_output,  # [batch_size, n_spk, T]
            "target": input_data["single"]  # [batch_size, n_spk, T]
        }

    def collect_validation_metrics(self, val_steps, dataset):
        val_datasets_list = dataset.get_parts_datasets_list()
        
        val_datasets_part_names = dataset.get_parts_names()
        logs = {}

        for part_id, part_name in enumerate(val_datasets_part_names):
            sum_step_losses = {
                "SI_SNR": 0,
                "SDR": 0
            }
            sum_step_sizes = 0
            for val_step in val_steps:
                val_step_size = len(val_step["preds"])

                sum_step_losses["SI_SNR"] += permutation_invariant_training(
                    val_step["preds"], val_step["target"],
                    scale_invariant_signal_noise_ratio,
                    mode="speaker-wise", eval_func="max"
                )[0].cpu().detach().sum().item() 

                sum_step_losses["SDR"] += permutation_invariant_training(
                    val_step["preds"], val_step["target"],
                    scale_invariant_signal_distortion_ratio,
                    mode="speaker-wise", eval_func="max"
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
    parser.add_argument("--src-wav", type=str, required=True)
    parser.add_argument("--tgt-wavs", type=str, nargs="+", required=True)
    return parser.parse_args()


def main(args):
    cfg = OmegaConf.load(args.config)
    cfg["model"]["exp_dir"] = os.path.abspath(os.path.dirname(args.config))
    model = load_class_by_config(cfg.model)
    src_wav, sr = torchaudio.load(args.src_wav)
    src_wav = torchaudio.functional.resample(src_wav, orig_freq=sr, new_freq=16_000)
    src_wav = src_wav[0]
    
    x = src_wav.unsqueeze(dim=0).unsqueeze(dim=0)  # [1, 1, T]
    with torch.no_grad():
        y = model.net(x)[0].squeeze(dim=0)  # [n_spk, T]

    # print(x.shape, y.shape)
    
    for i, (yi, tgt_wav) in enumerate(zip(y, args.tgt_wavs)):
        print(yi.shape)
        plt.subplot(len(y), 1, i + 1)
        plt.plot(yi)
        torchaudio.save(
            tgt_wav,
            yi.unsqueeze(dim=0),
            16_000,
            bits_per_sample=16,
            format="wav"
        )

    plt.tight_layout()
    plt.savefig("tmp.png")
    
    # x = torch.randn(2, 1, 160000)
    # nnet = TasNet(num_spk=10, subsampling=3)
    # s = nnet(x)
    # print(s.shape)
    # print(s)


if __name__ == "__main__":
    args = parse_args()
    main(args)
