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
import argparse
from omegaconf import OmegaConf
from src.utils import load_class_by_args, load_class_by_config
import pandas as pd


class CRNN(nn.Module):

    def __init__(
        self,
        channels: List[int] = None,
        rnn_input_size: int = None,
        rnn_hidden_size: int = None,
        n_heads: int = 1,
        kernel_size: List[int] = None,
        avg_kernel_size: List[List[int]] = None,
        output_dimenstion: int = 10,
        median_filter_size: int = None,
        loss: dict = {},
        augs: dict = {},
        freeze: bool = False,
        normalization: str = "batch",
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
        self.rnn_hidden_size = rnn_hidden_size if rnn_hidden_size is not None else channels[-1]

        assert self.rnn_hidden_size % n_heads == 0

        self.rnns = nn.ModuleList([
            nn.GRU(
                input_size=self.rnn_input_size,
                hidden_size=self.rnn_hidden_size // n_heads,
                num_layers=2,
                batch_first=True,
                bidirectional=True
            )
            for _ in range(n_heads)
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

        self.fc_adapter = None
        if fc_adapter is not None:
            self.fc_adapter = load_class_by_args(fc_adapter)

        self.inject_embeddings = inject_embeddings

        self.emb_db = None
        if inject_emb_db:
            self.emb_db = load_class_by_args(inject_emb_db)

        self.embedder = None
        if inject_embedder:
            self.embedder = load_class_by_args(inject_embedder)

        print("=" * 100)
        for name, param in self.named_parameters():
            if param.requires_grad:
                print(name)
        print("=" * 100)

    def forward(self, x: torch.tensor = None, embeddings: torch.tensor = None, *args, **kwargs) -> torch.tensor:
        if self.freeze:
            self.eval()
            self.rnn.train()
            self.fc_adapter.train()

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

        assert \
            int(self.inject_embeddings is not None) + \
            int(self.emb_db is not None) + \
            int(self.embedder is not None) <= 1

        if self.inject_embeddings is not None:
            T = x.shape[1]
            
            if "pref" in self.inject_embeddings:
                embeddings = embeddings[:, :self.inject_embeddings["pref"], :]  # [batch_size, F, T]
            
            if "stride" in self.inject_embeddings:
                embeddings = embeddings[:, :, ::self.inject_embeddings["stride"]]

            embeddings = F.interpolate(embeddings, size=T)  # [batch_size, F, T]
            embeddings = embeddings.transpose(1, 2)  # [batch_size, T, F]
            x = torch.cat((x, embeddings), dim=2)  # [batch_size, T, F]

        if self.emb_db is not None:
            T = x.shape[1]
            embeddings = self.emb_db(x)  # [batch_size, T, F]
            embeddings = embeddings.transpose(1, 2)  # [batch_size, F, T]
            embeddings = F.interpolate(embeddings, size=T)  # [batch_size, F, T]
            embeddings = embeddings.transpose(1, 2)  # [batch_size, T, F]
            x = torch.cat((x, embeddings), dim=2)  # [batch_size, T, F]

        if self.embedder is not None:
            embeddings = self.embedder(x)  # [batch_size, T, F]
            output["embedder_output"] = embeddings
            x = torch.cat((x, embeddings), dim=2)  # [batch_size, T, F]

        x = torch.stack([rnn(x)[0] for rnn in self.rnns])  # [n_heads, batch_size, T, F]
        x = x.permute(1, 2, 3, 0)  # [batch_size, T, F, n_heads]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # [batch_size, T, F]

        strong_pred = self.fc(x)  # [batch_size, T, n_labels]
        if self.fc_adapter is not None:
            A = self.fc_adapter(x)
            if os.environ.get("DEBUG", False):
                print(f"APPLY FC ADA : x = {x.shape} | strong_pred = {strong_pred.shape} | A = {A.shape}")
            strong_pred = strong_pred + A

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
        
        part_ids = torch.stack(batch["part_id"]).reshape(-1)       # [batch_size]
        batch_size = label.shape[0]
        part_name_to_mask = {
            part.name: part_ids == part_id
            for part_id, part in enumerate(self.loss.batch_parts)
        }

        if self.training and "mixup" in self.loss.get("augs", {}) and np.random.uniform(0, 1) < self.loss.augs.mixup.p:
            for part_names in self.loss.augs.mixup.parts:
                mixup_mask = torch.zeros(batch_size).to(mel_spec.device).bool()
                for part_name in part_names:
                    mixup_mask |= part_name_to_mask[part_name]

                log_mel_spec[mixup_mask], label[mixup_mask] = mixup(
                    [log_mel_spec[mixup_mask], label[mixup_mask]],
                    coef=self.loss.augs.mixup.coef
                )

        input_data = {
            "x": log_mel_spec,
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
            loss = F.binary_cross_entropy(
                input=student_model_output["strong_pred"],  # [batch_size, n_labels, T]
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
        
            student_pred_strong = student_model_output["strong_pred"]
            student_pred_weak = student_model_output["weak_pred"]
            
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

            if self.loss.max_weight > 0:
                teacher_pred_strong = teacher_model_output["strong_pred"]
                teacher_pred_weak = teacher_model_output["weak_pred"]

                self_supervised_strong_loss = F.mse_loss(input=student_pred_strong, target=teacher_pred_strong)
                self_supervised_weak_loss = F.mse_loss(input=student_pred_weak, target=teacher_pred_weak)
                self_supervised_loss = self_supervised_strong_loss + self_supervised_weak_loss
            else:
                self_supervised_loss = torch.tensor(0.0).to(student_supervised_loss)

            embedder_loss = torch.tensor(0.0).to(student_supervised_loss)
            if self.embedder is not None:
                embedder_loss = self.embedder.calculate_loss(
                    student_model_output["embedder_output"],
                    input_data["embeddings"],
                )

            # print(f"self_supervised_loss = {self_supervised_loss}")
            # print(f"embedder_loss = {embedder_loss}")

            loss = student_supervised_loss + \
                self_supervised_loss * weight * self.loss.max_weight + \
                embedder_loss
        elif self.loss.type == "embeddings":
            strong_pred = student_model_output["strong_pred"]  # [batch_size, emb_dim, T_out]
            target_embeddings = input_data["embeddings"]  # [batch_size, emd_dim, T_emb_out]
            target_embeddings = F.interpolate(target_embeddings, size=strong_pred.shape[-1])  # [batch_size, emb_dim, T_out]
            loss = F.mse_loss(input=strong_pred, target=target_embeddings)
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
                labels = val_datasets_list[part_id].get_labels()

                tmp_df = pd.read_csv(ground_truth_tsv_path, sep="\t")
                
                exist_filenames = set(tmp_df[tmp_df.apply(lambda x: x["event_label"] in labels, axis=1)]["filename"])
                tmp_df = tmp_df[tmp_df.apply(lambda x: x["event_label"] in labels or x["filename"] not in exist_filenames, axis=1)]
                tmp_df["onset"] = tmp_df.apply(lambda x: x["onset"] if x["event_label"] in labels else 0.0, axis=1)
                tmp_df["offset"] = tmp_df.apply(lambda x: x["offset"] if x["event_label"] in labels else 0.0, axis=1)
                tmp_df["event_label"] = tmp_df.apply(lambda x: x["event_label"] if x["event_label"] in labels else labels[0], axis=1)
                tmp_df = tmp_df.drop_duplicates()
                tmp_ground_truth_tsv_path = os.path.join(tmpdirname, "tmp_ground_truth_tsv_path.tsv")
                tmp_df.to_csv(tmp_ground_truth_tsv_path, sep="\t", index=False)

                durations_tsv_path = os.path.join(tmpdirname, "durations.tsv")
                durations_df = val_datasets_list[part_id] \
                    .sub_parts[0]["df"][["filename", "duration"]] \
                    .drop_duplicates(subset=["filename"]) \
                    .reset_index(drop=True)
                durations_df.to_csv(durations_tsv_path, sep="\t", index=False)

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

                for i, arr in enumerate(arrs):
                    meta_info = val_datasets_list[part_id].get_meta_info(i)[0]  # any row
                    T = arr.shape[0]
                    sed_scores_eval.io.write_sed_scores(
                        arr,
                        os.path.splitext(os.path.join(scores_dir, meta_info["filename"]))[0] + ".tsv",
                        timestamps=np.arange(T + 1) * meta_info["duration"] / T,
                        event_classes=labels
                    )
                
                if os.environ.get("DEBUG", False):
                    torch.save(arrs, f"arrs.{part_name}.ckpt")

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
    batch = next(iter(model.train_dataloader()))
    model.training_step(batch, 0)
    model.validation_step(batch, 0)
    # model.on_validation_epoch_end()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
    print("OK", flush=True)
