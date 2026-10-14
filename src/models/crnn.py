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
import sed_scores_eval
from sed_scores_eval import collar_based, intersection_based
from src.data.augs import mixup
import json
import argparse
from omegaconf import OmegaConf
from src.utils import load_class_by_args, load_class_by_config
import pandas as pd


class CRNN(nn.Module):

    def __init__(
        self,
        channels: List[int] = None,
        rnn_input_size: int = None,
        rnn_hidden_size: List[int] = None,
        kernel_size: List[int] = None,
        avg_kernel_size: List[List[int]] = None,
        output_dimenstion: int = 10,
        median_filter_size: int = None,
        loss: dict = {},
        augs: dict = {},
        freeze: bool = False,
        normalization: str = "layer",
        pooling=[],
        input_name: str = None,
        fc_adapter: dict = None,
        inject_embeddings: dict = None,
        inject_emb_db: dict = None,
        inject_embedder: dict = None,
    ):
        super().__init__()
        
        self.pool = nn.Sequential(*[nn.AvgPool2d((x, y)) for x, y in pooling])

        self.cnn = CNN(
            n_in_channel=channels[0],
            activation="Relu",
            conv_dropout=0,
            kernel_size=kernel_size,
            nb_filters=channels[1:],
            pooling=avg_kernel_size,
            normalization=normalization
        )
        
        self.rnn_input_size = rnn_input_size if rnn_input_size is not None else channels[-1]
        self.rnn_hidden_size = sum(rnn_hidden_size) if rnn_hidden_size is not None else channels[-1]

        self.rnns = nn.ModuleList([
            nn.GRU(
                input_size=self.rnn_input_size,
                hidden_size=hs,
                num_layers=2,
                batch_first=True,
                bidirectional=True
            )
            for hs in rnn_hidden_size
        ])

        self.fc = nn.Sequential(
            nn.Linear(2 * self.rnn_hidden_size, output_dimenstion)
        )

        self.attn_fc = nn.Sequential(nn.Linear(2 * self.rnn_hidden_size, output_dimenstion), nn.Softmax(dim=1))  # 1 is the time axis

        self.output_dimenstion = output_dimenstion
        self.median_filter_size = median_filter_size
        self.loss = loss
        self.augs = augs

        self.freeze = freeze
        if self.freeze:
            print(f"FREEZE CRNN MODEL")
            for param in self.parameters():
                param.requires_grad = False

        self.input_name = input_name

    def forward(self, x: torch.tensor = None, embeddings: torch.tensor = None, *args, **kwargs) -> torch.tensor:
        if self.freeze:
            self.eval()
            self.rnn.train()
        """
        x: tensor of shape [batch_size, C, T, F]
        embeddings: [batch_size, F, T]
        """

        output = {}
 
        if self.input_name is not None:
            x = kwargs[self.input_name]
 
        x = self.pool(x)
        x = self.cnn(x)["x"]  # [batch_size, C, T, F]
        x = x.mean(dim=-1)  # [batch_size, C, T]
        x = torch.transpose(x, 1, 2)  # [batch_size, T, emb_dim]

        x = [rnn(x)[0] for rnn in self.rnns]  # list of [batch_size, T, F_i]        
        x = torch.cat(x, dim=2)  # [batch_size, T, F]

        strong_pred = self.fc(x)  # [batch_size, T, n_labels]
        strong_pred = F.sigmoid(strong_pred)
        strong_pred = torch.permute(strong_pred, (0, 2, 1))  # [batch_size, n_labels, T]

        # self attention for weak predictions
        attn = self.attn_fc(x)  # [batch_size, T, n_labels]
        attn = torch.permute(attn, (0, 2, 1))  # [batch_size, n_labels, T]
        weak_pred = (strong_pred * attn).sum(dim=2)  # [batch_size, n_labels]

        if self.loss.get("type") != "embeddings":
            strong_pred = torch.clamp(strong_pred, min=0, max=1)  # [batch_size, n_labels, T]
            weak_pred = torch.clamp(weak_pred, min=0, max=1)  # [batch_size, n_labels]

        output["strong_pred"] = strong_pred
        output["weak_pred"] = weak_pred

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
        
        label = torch.stack(batch["label"])         # [batch_size, n_labels, T]        
        
        input_data = {
            "x": log_mel_spec,
            "label": label,
            "original_filename": batch["original_filename"],
            "duration": batch["duration"]
        }

        return input_data

    def calculate_loss(self, input_data, student_model_output, batch, *args, **kwargs):
        label = input_data["label"]         # [batch_size, n_labels, T]

        if label.shape[0] == 0:
            return torch.tensor(0.0)

        if self.loss.type == "bce":
            loss = F.binary_cross_entropy(
                input=student_model_output["strong_pred"],  # [batch_size, n_labels, T]
                target=label
            )
        elif self.loss.type == "pseudo":
            student_pred_strong = student_model_output["strong_pred"]

            if student_pred_strong.shape[2] != label.shape[2]:
                label = F.interpolate(label, student_pred_strong.shape[2])  # [batch_size, n_labels, T]

            loss = F.mse_loss(input=student_pred_strong, target=label)

        else:
            raise ValueError(f"Can not recognize loss.type = {self.loss.type}")

        return loss
    
    def calculate_distillation_loss(self, student_model_output, teacher_model_output):
        student_strong_pred = student_model_output["strong_pred"]
        teacher_strong_pred = teacher_model_output["strong_pred"]
        return F.mse_loss(
            input=student_strong_pred,
            target=teacher_strong_pred
        )

    def validate(self, model_output, batch, input_data, *args, **kwargs):
        strong_pred = model_output["strong_pred"]  # [batch_size, n_labels, T]
        
        return {
            "pred_strong": strong_pred,
            "out_frames": batch["out_frames"],
            "original_filename": batch["original_filename"],
            "duration": batch["duration"]
        }

    def collect_validation_metrics(self, val_steps, dataset):
        logs = {}
        for part_id, part_name in enumerate(["devtest"]):
            with tempfile.TemporaryDirectory() as tmpdirname:
                ground_truth_tsv_path = "/home/jovyan/shares/SR004.nfs3/mksurkov/classification/data/DCASE_task_4/from_pseudo/dcase_task_4_data/manifests/validation.tsv"
                labels = [
                    "Alarm_bell_ringing",
                    "Blender",
                    "Cat",
                    "Dishes",
                    "Dog",
                    "Electric_shaver_toothbrush",
                    "Frying",
                    "Running_water",
                    "Speech",
                    "Vacuum_cleaner"
                ]
                
                median_filter_size = self.median_filter_size
                
                tmp_df = pd.read_csv(ground_truth_tsv_path, sep="\t")
                
                exist_filenames = set()
                for val_step in val_steps:
                    exist_filenames |= set(val_step["original_filename"])
                tmp_df = tmp_df[tmp_df.apply(lambda x: x["filename"] in exist_filenames, axis=1)]
                # tmp_df = tmp_df[tmp_df.apply(lambda x: x["event_label"] in labels or x["filename"] not in exist_filenames, axis=1)]
                # tmp_df["onset"] = tmp_df.apply(lambda x: x["onset"] if x["event_label"] in labels else 0.0, axis=1)
                # tmp_df["offset"] = tmp_df.apply(lambda x: x["offset"] if x["event_label"] in labels else 0.0, axis=1)
                # tmp_df["event_label"] = tmp_df.apply(lambda x: x["event_label"] if x["event_label"] in labels else labels[0], axis=1)
                tmp_df = tmp_df.drop_duplicates()
                tmp_ground_truth_tsv_path = os.path.join(tmpdirname, "tmp_ground_truth_tsv_path.tsv")
                tmp_df.to_csv(tmp_ground_truth_tsv_path, sep="\t", index=False)

                durations_tsv_path = os.path.join(tmpdirname, "durations.tsv")
                durations_df = tmp_df
                durations_df.to_csv(durations_tsv_path, sep="\t", index=False)

                scores_dir = os.path.join(tmpdirname, "scores")
                os.makedirs(scores_dir, exist_ok=True)

                # print(f"cnt = {sum([len(x) for for x in val_step['duration']])}")
                print(f"cnt = {sum([len(val_step['duration']) for val_step in val_steps])}", flush=True)
                print(f"durations_df = {len(durations_df)} | tmp_df = {len(tmp_df)} | exist_filenames = {len(exist_filenames)}")

                arrs = []
                original_filenames = []
                durations = []
                for val_step in val_steps:
                    for sample_strong_pred, T, original_filename, duration in zip(
                        val_step["pred_strong"],
                        val_step["out_frames"],
                        val_step["original_filename"],
                        val_step["duration"]
                    ):
                        arr = median_filter(np.transpose(sample_strong_pred.float().cpu().numpy(), (1, 0))[:T, :], size=(median_filter_size, 1))
                        arrs.append(arr)
                        original_filenames.append(original_filename)
                        durations.append(duration)

                for i, (arr, original_filename, duration) in enumerate(zip(arrs, original_filenames, durations)):
                    T = arr.shape[0]
                    sed_scores_eval.io.write_sed_scores(
                        arr,
                        os.path.splitext(os.path.join(scores_dir, original_filename))[0] + ".tsv",
                        timestamps=np.arange(T + 1) * duration.item() / T,
                        event_classes=labels
                    )

                psds1, single_class_psds, psd_roc, single_class_psd_rocs = intersection_based.psds(
                    scores=scores_dir,
                    ground_truth=tmp_ground_truth_tsv_path,
                    audio_durations=durations_tsv_path,
                    dtc_threshold=0.7,
                    gtc_threshold=0.7,
                    alpha_st=1,
                    alpha_ct=0,
                    max_efpr=100,
                )
                logs[f"psds1_median_filter_size.{part_name}"] = psds1

                f_best, p_best, r_best, thresholds_best, stats_best = collar_based.best_fscore(
                    scores=scores_dir,
                    ground_truth=tmp_ground_truth_tsv_path,
                    onset_collar=0.2,
                    offset_collar=0.2,
                    offset_collar_rate=0.2,
                    time_decimals=5,
                )

                collar_based_metrics = collar_based.reference.metrics(
                    scores=scores_dir,
                    ground_truth=tmp_ground_truth_tsv_path,
                    # threshold=0.5,
                    threshold=thresholds_best,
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
    print(sum(p.numel() for p in model.net.parameters()) / 1e6, "M")
    batch = next(iter(model.train_dataloader()))
    model.training_step(batch, 0)
    model.validation_step(batch, 0)
    # model.on_validation_epoch_end()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
    print("OK", flush=True)
