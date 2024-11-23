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
from torchmetrics.audio import PermutationInvariantTraining, ScaleInvariantSignalNoiseRatio
from torchmetrics.functional.audio import scale_invariant_signal_noise_ratio


class ConvTasSpeechSeparation(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.pit = PermutationInvariantTraining(
            scale_invariant_signal_noise_ratio,
            mode="speaker-wise",
            eval_func="max"
        )
        self.si_snr = ScaleInvariantSignalNoiseRatio()

    def forward(self, x: torch.tensor = None, *args, **kwargs) -> torch.tensor:
        # x: [batch_size, n_spk, T]
        return x

    def prepare_input_data(self, batch, *args, **kwargs):
        if len(batch["mix"]) == 0:
            return

        mix = torch.stack(batch["mix"])        # [batch_size, 1, T]
        single = torch.stack(batch["single"])  # [batch_size, n_spk, T]

        print(f"DEBUG mix: {mix.shape}")
        print(f"DEBUG single: {single.shape}")

        input_data = {
            "x": mix,        # [batch_size, 1, T]
            "single": single  # [batch_size, n_spk, T]
        }

        return input_data

    def calculate_loss(self, input_data, student_model_output, teacher_model_output, batch, weight, *args, **kwargs):
        single = input_data["single"]   # [batch_size, n_spk, T]
        return self.pit(student_model_output, single)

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
            sum_step_losses = 0
            sum_step_sizes = 0
            for val_step in val_steps:
                val_step_loss = self.pit(val_step["preds"], val_step["target"]) \
                    .cpu().detach().item()
                val_step_size = len(val_step["preds"])
                
                sum_step_losses += val_step_loss * val_step_size
                sum_step_sizes += val_step_size
            
            val_loss = sum_step_losses / (sum_step_sizes + 1e-9)

            logs[f"SI_SNR"] = val_loss

        return logs

    def predict(self, model_output, batch, *args, **kwargs):
        return self.validate(model_output=model_output, batch=batch, *args, **kwargs)

    def post_process_predictions(self, dataset_id, dataset, predictions, inference_dir, *args, **kwargs):
        metrics = self.collect_validation_metrics(predictions, dataset)
        metrics_path = os.path.join(inference_dir, f"metrics.{dataset_id}.json")
        with open(metrics_path, "w") as fd:
            json.dump(metrics, fd, indent=2)
