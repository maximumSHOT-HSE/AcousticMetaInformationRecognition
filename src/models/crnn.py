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


class CRNN(nn.Module):

    def __init__(
        self,
        channels: List[int] = None,
        kernel_size: List[int] = None,
        avg_kernel_size: List[List[int]] = None,
        median_filter_size: int = None
    ):
        super().__init__()

        self.cnn = CNN(
            n_in_channel=channels[0],
            activation="Relu",
            conv_dropout=0,
            kernel_size=kernel_size,
            nb_filters=channels[1:],
            pooling=avg_kernel_size,
            normalization="batch"
        )

        self.rnn = nn.GRU(input_size=channels[-1], hidden_size=channels[-1], num_layers=2, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(nn.Linear(2 * channels[-1], 10), nn.Sigmoid())

        self.attn_fc = nn.Sequential(nn.Linear(2 * channels[-1], 10), nn.Softmax(dim=1))  # 1 is the time axis

        self.median_filter_size = median_filter_size

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        x: tensor of shape [batch_size, C, T, F]
        """
 
        x = self.cnn(x)  # [batch_size, C, T, F]

        x = x.mean(dim=-1)  # [batch_size, C, T]
        x = torch.transpose(x, 1, 2)  # [batch_size, T, emb_dim]

        x = self.rnn(x)[0]

        strong_pred = self.fc(x)  # [batch_size, T, n_labels]
        strong_pred = torch.permute(strong_pred, (0, 2, 1))  # [batch_size, n_labels, T]
        
        # self attention for weak predictions
        attn = self.attn_fc(x)  # [batch_size, T, n_labels]
        attn = torch.permute(attn, (0, 2, 1))  # [batch_size, n_labels, T]
        weak_pred = (strong_pred * attn).sum(dim=2)  # [batch_size, n_labels]

        strong_pred = torch.clamp(strong_pred, min=0, max=1)  # [batch_size, n_labels, T]
        weak_pred = torch.clamp(weak_pred, min=0, max=1)  # [batch_size, n_labels]

        return strong_pred, weak_pred
    
    def calculate_loss(self, model_output, label):
        # label: [batch_size, n_labels, T]
        strong_pred, weak_pred = model_output  # [batch_size, n_labels, T]
        strong_loss = F.binary_cross_entropy(
            input=strong_pred,
            target=label
        )
        return strong_loss
    
    def validate(self, model_output, label, batch):
        # label: [batch_size, n_labels, T]
        strong_pred, _ = model_output  # [batch_size, n_labels, T]
        return {
            "part_ids": batch["part_id"],
            "pred_strong": strong_pred,
            "out_frames": batch["out_frames"]
        }

    def collect_validation_metrics(self, val_steps, dataset):
        val_datasets_list = dataset.get_parts_datasets_list()
        val_datasets_part_names = dataset.get_parts_names()
        logs = {}
        for part_id, part_name in enumerate(val_datasets_part_names):
            ground_truth_tsv_path = val_datasets_list[part_id].sub_parts[0]["meta_info_tsv_path"]
            median_filter_size = self.median_filter_size
            with tempfile.TemporaryDirectory() as tmpdirname:
                durations_tsv_path = os.path.join(tmpdirname, "durations.tsv")
                val_datasets_list[part_id] \
                    .sub_parts[0]["df"][["filename", "duration"]] \
                    .drop_duplicates(subset=["filename"]) \
                    .reset_index(drop=True) \
                    .to_csv(durations_tsv_path, sep="\t", index=False)

                scores_dir = os.path.join(tmpdirname, "scores")
                os.makedirs(scores_dir, exist_ok=True)

                arrs = []
                for val_step in val_steps:
                    for sample_strong_pred, T, sample_part_id in zip(
                        val_step["pred_strong"],
                        val_step["out_frames"],
                        val_step["part_ids"]
                    ):
                        if sample_part_id != part_id:
                            continue
                        arr = median_filter(np.transpose(sample_strong_pred.cpu().numpy(), (1, 0))[:T, :], size=(median_filter_size, 1))
                        arrs.append(arr)

                labels = val_datasets_list[part_id].labels

                for i, arr in enumerate(arrs):
                    meta_info = val_datasets_list[part_id].get_meta_info(i)[0]  # any row
                    T = arr.shape[0]
                    sed_scores_eval.io.write_sed_scores(
                        arr,
                        os.path.splitext(os.path.join(scores_dir, meta_info["filename"]))[0] + ".tsv",
                        timestamps=np.arange(T + 1) * meta_info["duration"] / T,
                        event_classes=labels
                    )

                psds1, single_class_psds, psd_roc, single_class_psd_rocs = intersection_based.psds(
                    scores=scores_dir,
                    ground_truth=ground_truth_tsv_path,
                    audio_durations=durations_tsv_path,
                    dtc_threshold=0.7,
                    gtc_threshold=0.7,
                    alpha_st=1,
                    alpha_ct=0,
                    max_efpr=100,
                )
                logs[f"psds1_median_filter_size.{part_name}"] = psds1

                collar_based_metrics = collar_based.reference.metrics(
                    scores=scores_dir,
                    ground_truth=ground_truth_tsv_path,
                    threshold=0.5,
                    collar=0.2,
                    offset_collar_rate=0.2,
                )
                class_wise_metrics = collar_based_metrics.results_class_wise_metrics()
                avg_metrics = collar_based_metrics.results_class_wise_average_metrics()

                for metric_name, avg_metric_value in avg_metrics.items():
                    if metric_name in avg_metric_value:
                        logs[f"{metric_name}.{part_name}"] = avg_metric_value[metric_name]

                for label, label_metrics in class_wise_metrics.items():
                    for metric_name, metric_value in label_metrics.items():
                        if metric_name in metric_value:
                            logs[f"{metric_name}.{label}.{part_name}"] = metric_value[metric_name]
        return logs
