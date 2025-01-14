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
from collections import Counter


class ConvTasSoundsSeparation(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.pit = PermutationInvariantTraining(
            scale_invariant_signal_noise_ratio,
            mode="speaker-wise",
            eval_func="max"
        )

    def forward(self, num_spk_to_output, *args, **kwargs) -> torch.tensor:
        # num_spk_to_output: {num_spk: {output:, tcn_bottleneck_features:}}
        return num_spk_to_output

    def prepare_input_data(self, batch, *args, **kwargs):
        if len(batch["mix"]) == 0:
            return

        num_spk = torch.stack(batch["num_spk"]).reshape(-1)  # [batch_size]
        mix = torch.stack(batch["mix"])                      # [batch_size, 1, T]
        single = torch.stack(batch["single"])                # [batch_size, num_spk * T]

        input_data = {
            "input": mix,        # [batch_size, 1, T]
            "num_spk": num_spk,  # [batch_size]

            "single": single,    # [batch_size, num_spk, T],
        
            "part_id": torch.stack(batch["part_id"]).reshape(-1).long(),  # [batch_size]
        }

        return input_data

    def calculate_loss(self, input_data, student_model_output, teacher_model_output, batch, weight, *args, **kwargs):
        num_spk_to_output = student_model_output
        # num_spk_to_output: {num_spk: {output:, tcn_bottleneck_features:}}
        total_loss = None
        for num_spk, output_dict in num_spk_to_output.items():
            num_spk_mask = input_data["num_spk"] == num_spk
            single = input_data["single"][num_spk_mask]  # [batch_size, 1, sum_of_T]
            
            num_spk_batch_size = single.shape[0]
            if num_spk_batch_size == 0:
                continue

            single = single[:, :, :(single.shape[2] - (single.shape[2] % num_spk))]
            single = single.reshape(num_spk_batch_size, -1, num_spk).transpose(1, 2)  # [batch_size, num_spk, T]
            T = min(output_dict["output"].shape[2], single.shape[2])

            output_dict["output"] = output_dict["output"][:, :, :T]
            single = single[:, :, :T]

            num_spk_loss = -self.pit(output_dict["output"], single)
            total_loss = num_spk_loss if total_loss is None else total_loss + num_spk_loss
            
        return total_loss

    def validate(self, model_output, batch, input_data, *args, **kwargs):
        # num_spk_to_output: {num_spk: {output:, tcn_bottleneck_features:}}
        return {
            "part_id": input_data["part_id"].cpu(),  # [batch_size]
            "num_spk_to_output": {
                num_spk: {
                    "output": d["output"].cpu(),
                    "tcn_bottleneck_features": d["tcn_bottleneck_features"].cpu()
                }
                for num_spk, d in model_output.items()
            },
            "single": input_data["single"].cpu(),    # [batch_size, 1, sum_of_T],
            "num_spk": input_data["num_spk"].cpu()   # [batch_size]
        }

    def collect_validation_metrics(self, val_steps, dataset):
        val_datasets_list = dataset.get_parts_datasets_list()

        val_datasets_part_names = dataset.get_parts_names()
        logs = {}

        for part_id, part_name in enumerate(val_datasets_part_names):
            loss_info = Counter()
            for val_step in val_steps:
                for num_spk, output_dict in val_step["num_spk_to_output"].items():
                    num_spk_mask = val_step["num_spk"] == num_spk
                    single = val_step["single"][num_spk_mask]  # [batch_size, 1, sum_of_T]
                    
                    num_spk_batch_size = single.shape[0]
                    if num_spk_batch_size == 0:
                        continue
                    
                    single = single.reshape(num_spk_batch_size, -1, num_spk).transpose(1, 2)  # [batch_size, num_spk, T]
                    T = min(output_dict["output"].shape[2], single.shape[2])

                    output_dict["output"] = output_dict["output"][:, :, :T]
                    single = single[:, :, :T]

                    si_snr = permutation_invariant_training(
                        output_dict["output"],  # preds
                        single,                 # target
                        scale_invariant_signal_noise_ratio,
                        mode="speaker-wise",
                        eval_func="max"
                    )[0].cpu().detach().sum().item()

                    loss_info[f"{part_name}.SI_SNR.num_spk_{num_spk}"] += si_snr
                    loss_info[f"{part_name}.SI_SNR.num_spk_{num_spk}.size"] += num_spk_batch_size
                    loss_info[f"{part_name}.SI_SNR"] += si_snr
                    loss_info[f"{part_name}.SI_SNR.size"] += num_spk_batch_size

                    si_sdr = permutation_invariant_training(
                        output_dict["output"],  # preds
                        single,                 # target
                        scale_invariant_signal_distortion_ratio,
                        mode="speaker-wise",
                        eval_func="max"
                    )[0].cpu().detach().sum().item()

                    loss_info[f"{part_name}.SI_SDR.num_spk_{num_spk}"] += si_sdr
                    loss_info[f"{part_name}.SI_SDR.num_spk_{num_spk}.size"] += num_spk_batch_size
                    loss_info[f"{part_name}.SI_SDR"] += si_sdr
                    loss_info[f"{part_name}.SI_SDR.size"] += num_spk_batch_size

            for k, v in loss_info.items():
                if k.endswith(".size"):
                    logs[k] = v
                else:
                    logs[k] = v / (loss_info[f"{k}.size"] + 1e-9)

        print(logs)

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
    cfg["model"]["exp_dir"] = os.path.abspath(os.path.dirname(args.config))
    model = load_class_by_config(cfg.model)
    batch = next(iter(model.train_dl))
    # model.training_step(batch, 0)
    
    model.validation_step(batch, 0)
    model.on_validation_epoch_end()


if __name__ == "__main__":
    args = parse_args()
    main(args)
