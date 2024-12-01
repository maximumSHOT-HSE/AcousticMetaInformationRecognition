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
        speech_separation_subsampling: list,
        speaker_diarization
    ):
        super().__init__()
        
        self.speech_separation_model = load_class_by_args(speech_separation)
        self.speech_separation_subsampling = create_subsampling_layer(
            speech_separation_subsampling,
            self.speech_separation_model.feature_dim)
        
        self.speaker_diarization_model = load_class_by_args(speaker_diarization)

    def forward(self, x: torch.tensor = None, mix_audio: torch.tensor = None, *args, **kwargs) -> torch.tensor:
        """
        x: tensor of shape [batch_size, C, T, F]. Usually, it is log-mel-spec
        mix_audio: [batch_size, 1, T]
        """
        print("FORWARD")

        ss_output, tcn_bottleneck_features = self.speech_separation_model(mix_audio)
        # ss_output: [batch_size, num_spk, T]
        # tcn_bottleneck_features: [batch_size, feature_dim, L]

        tcn_bottleneck_features = self.speech_separation_subsampling(tcn_bottleneck_features)
        tcn_bottleneck_features = tcn_bottleneck_features.unsqueeze(dim=1)  # [batch_size, 1, feature_dim, L]
        tcn_bottleneck_features = tcn_bottleneck_features.transpose(2, 3)   # [batch_size, 1, L, feature_dim]

        print(x.shape, tcn_bottleneck_features.shape)

        tcn_bottleneck_features = F.adaptive_avg_pool2d(
            input=tcn_bottleneck_features,
            output_size=(x.shape[-2], x.shape[-1])
        )

        logits = self.speaker_diarization_model(
            x, tcn_bottleneck_features)
        
        exit(0)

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
            self_supervised_weak_loss = F.mse_loss(input=student_pred_weak, target=teacher_pred_weak)
            self_supervised_loss = self_supervised_strong_loss + self_supervised_weak_loss
            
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
    

if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
