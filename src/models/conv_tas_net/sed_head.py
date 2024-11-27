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
from tqdm import tqdm


class ConvTasSED(nn.Module):
    
    def __init__(self, median_filter_size, loss):
        super().__init__()
        self.median_filter_size = median_filter_size
        self.loss = loss

    def forward(self, x: torch.tensor = None, *args, **kwargs) -> torch.tensor:
        # x: [batch_size, n_labels, T]
        strong_pred = F.sigmoid(x)
        return strong_pred, None  # [batch_size, n_labels, T]

    def prepare_input_data(self, batch, *args, **kwargs):
        if len(batch["wav"]) == 0:
            return

        wav = torch.stack(batch["wav"])   # [batch_size, 1, T]
        label = torch.stack(batch["label"])         # [batch_size, n_labels, T]
        
        part_ids = torch.stack(batch["part_id"]).reshape(-1)       # [batch_size]
        batch_size = label.shape[0]
        part_name_to_mask = {
            part.name: part_ids == part_id
            for part_id, part in enumerate(self.loss.batch_parts)
        }

        if self.training and "mixup" in self.loss.get("augs", {}) and np.random.uniform(0, 1) < self.loss.augs.mixup.p:
            for part_names in self.loss.augs.mixup.parts:
                mixup_mask = torch.zeros(batch_size).to(wav.device).bool()
                for part_name in part_names:
                    mixup_mask |= part_name_to_mask[part_name]

                wav[mixup_mask], label[mixup_mask] = mixup(
                    [wav[mixup_mask], label[mixup_mask]],
                    coef=self.loss.augs.mixup.coef
                )

        input_data = {
            "x": wav,  # [batch_size, 1, T]
            "label": label,
            "filename": batch["filename"]
        }
        
        if "embeddings" in batch:
            input_data["embeddings"] = torch.stack(batch["embeddings"])  # [batch_size, F, T]

        return input_data

    def calculate_loss(self, input_data, student_model_output, teacher_model_output, batch, weight, *args, **kwargs):
        label = input_data["label"]         # [batch_size, n_labels, T]

        if label.shape[0] == 0:
            return torch.tensor(0.0)

        if self.loss.type == "bce":
            strong_pred, _ = student_model_output  # [batch_size, n_labels, T]
            loss = F.binary_cross_entropy(
                input=strong_pred,
                target=label
            )
        elif self.loss.type == "mean_teacher":
            part_ids = torch.stack(batch["part_id"]).reshape(-1)       # [batch_size]
            batch_size = label.shape[0]
            part_name_to_mask = {
                part.name: part_ids == part_id
                for part_id, part in enumerate(self.loss.batch_parts)
            }
            
            strong_mask = torch.zeros(batch_size).to(label.device).bool()
            weak_mask = torch.zeros(batch_size).to(label.device).bool()
            for part_name, mask in part_name_to_mask.items():
                if "strong" in part_name:
                    strong_mask |= mask
                if "weak" in part_name:
                    weak_mask |= mask

            labels_weak = label[weak_mask][:, :, 0]  # [batch_size, n_labels]
            labels_strong = label[strong_mask]        # [batch_size, n_labels, T_out]
        
            student_pred_strong, student_pred_weak = student_model_output
            
            if student_pred_strong.isnan().any():
                return None

            supervised_loss_type = self.loss.get("supervised_loss_type", "labeled")
            if supervised_loss_type == "labeled":
                student_strong_loss = F.binary_cross_entropy(input=student_pred_strong[strong_mask], target=labels_strong) if labels_strong.shape[0] > 0 else torch.tensor(0.0)
                student_weak_loss = F.binary_cross_entropy(input=student_pred_weak[weak_mask], target=labels_weak) if labels_weak.shape[0] > 0 else torch.tensor(0.0)
                student_supervised_loss = student_strong_loss + student_weak_loss
            elif supervised_loss_type == "pseudo":
                if student_pred_strong.shape[2] != label.shape[2]:
                    assert abs(student_pred_strong.shape[2] - label.shape[2]) <= 1
                    label = F.interpolate(label, student_pred_strong.shape[2])

                student_supervised_loss = F.mse_loss(input=student_pred_strong, target=label)
            else:
                raise ValueError(f"Unrecognized supervised loss type: {supervised_loss_type}")

            teacher_pred_strong, teacher_pred_weak = teacher_model_output
            
            self_supervised_strong_loss = F.mse_loss(input=student_pred_strong, target=teacher_pred_strong)
            # self_supervised_weak_loss = F.mse_loss(input=student_pred_weak, target=teacher_pred_weak)
            self_supervised_loss = self_supervised_strong_loss  # + self_supervised_weak_loss
            
            loss = student_supervised_loss + self_supervised_loss * weight * self.loss.max_weight
        elif self.loss.type == "embeddings":
            strong_pred, _ = student_model_output  # [batch_size, emb_dim, T_out]
            target_embeddings = input_data["embeddings"]  # [batch_size, emd_dim, T_emb_out]
            target_embeddings = F.interpolate(target_embeddings, size=strong_pred.shape[-1])  # [batch_size, emb_dim, T_out]
            loss = F.mse_loss(input=strong_pred, target=target_embeddings)
        else:
            raise ValueError(f"Can not recognize loss.type = {self.loss.type}")

        return loss
    
    def calculate_distillation_loss(self, student_model_output, teacher_model_output):
        student_strong_pred, _ = student_model_output
        teacher_strong_pred, _ = teacher_model_output
        return F.mse_loss(input=student_strong_pred, target=teacher_strong_pred)

    def validate(self, model_output, batch, input_data, *args, **kwargs):
        strong_pred, _ = model_output  # [batch_size, n_labels, T]

        assert not strong_pred.isnan().any()

        if self.loss.type == "embeddings":
            target_embeddings = input_data["embeddings"]  # [batch_size, emd_dim, T_emb_out]
            target_embeddings = F.interpolate(target_embeddings, size=strong_pred.shape[-1])  # [batch_size, emb_dim, T_out]
            return {
                "part_ids": batch["part_id"],
                "mse_loss": F.mse_loss(input=strong_pred, target=target_embeddings, reduction="none").mean(dim=-1).mean(dim=-1)  # [batch_size]
            }

        return {
            "part_ids": batch["part_id"],
            "pred_strong": strong_pred,
            "out_frames": batch["out_frames"]
        }

    def collect_validation_metrics(self, val_steps, dataset):
        val_datasets_list = dataset.get_parts_datasets_list()
        
        val_datasets_part_names = dataset.get_parts_names()
        logs = {}
        
        if self.loss.type == "embeddings":
            total_mse_loss = 0
            total_size = 0
            for part_id, part_name in enumerate(val_datasets_part_names):
                for val_step in val_steps:
                    for sample_mse_loss, sample_part_id in zip(
                        val_step["mse_loss"],
                        val_step["part_ids"]
                    ):
                        if sample_part_id != part_id:
                            continue
                        total_mse_loss += sample_mse_loss
                        total_size += 1

            total_mse_loss /= total_size
            return {
                "mse_loss": total_mse_loss
            }

        for part_id, part_name in enumerate(val_datasets_part_names):
            ground_truth_tsv_path = val_datasets_list[part_id].sub_parts[0]["meta_info_tsv_path"]
            median_filter_size = self.median_filter_size
            with tempfile.TemporaryDirectory() as tmpdirname:
                # tmpdirname = "/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/tmp"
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

                for i, arr in tqdm(enumerate(arrs)):
                    meta_info = val_datasets_list[part_id].get_meta_info(i)[0]  # any row
                    T = arr.shape[0]
                    sed_scores_eval.io.write_sed_scores(
                        arr,
                        os.path.splitext(os.path.join(scores_dir, meta_info["filename"]))[0] + ".tsv",
                        timestamps=np.arange(T + 1) * meta_info["duration"] / T,
                        event_classes=labels
                    )

                print(f"Start calculating PSDS", flush=True)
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
                print(f"Finish calculating PSDS", flush=True)
                logs[f"psds1_median_filter_size.{part_name}"] = psds1
                print(f"Start calculating F1-score", flush=True)
                collar_based_metrics = collar_based.reference.metrics(
                    scores=scores_dir,
                    ground_truth=ground_truth_tsv_path,
                    threshold=0.5,
                    collar=0.2,
                    offset_collar_rate=0.2,
                )
                print(f"Start calculating class-wise", flush=True)
                class_wise_metrics = collar_based_metrics.results_class_wise_metrics()
                print(f"Start calculating avg metrics", flush=True)
                avg_metrics = collar_based_metrics.results_class_wise_average_metrics()
                print(f"Finish calculating", flush=True)

                for metric_name, avg_metric_value in avg_metrics.items():
                    if metric_name in avg_metric_value:
                        logs[f"{metric_name}.{part_name}"] = avg_metric_value[metric_name]

                for label, label_metrics in class_wise_metrics.items():
                    for metric_name, metric_value in label_metrics.items():
                        if metric_name in metric_value:
                            logs[f"{metric_name}.{label}.{part_name}"] = metric_value[metric_name]
        return logs

    def predict(self, model_output, batch, *args, **kwargs):
        return self.validate(model_output=model_output, batch=batch, *args, **kwargs)

    def post_process_predictions(self, dataset_id, dataset, predictions, inference_dir, *args, **kwargs):
        metrics = self.collect_validation_metrics(predictions, dataset)
        metrics_path = os.path.join(inference_dir, f"metrics.{dataset_id}.json")
        with open(metrics_path, "w") as fd:
            json.dump(metrics, fd, indent=2)
