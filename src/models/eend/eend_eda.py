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
    
    def __init__(self, pooling=[]):
        super().__init__()
        self.pool = nn.Sequential(*[nn.AvgPool2d((x, y)) for x, y in pooling])

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        x: [B, C, T, F]
        """
        x = self.pool(x)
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
        lambda_exist: float = 0.2,
        
        median_filter_size: int = 1,
        
        mask_event_types: dict = None,
        
        input_name: str = None,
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
        
        self.mask_event_types = mask_event_types
        self.median_filter_size = median_filter_size
        
        self.input_name = input_name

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
        mask: torch.tensor = None,
        *args, **kwargs
    ) -> torch.tensor:
        # x: [batch_size, C, T, F]
        # mask: [batch_size, n_labels]

        if self.input_name is not None:
            x = kwargs[self.input_name]

        input = self.merge_input(x, tcn_bottleneck_features)  # [B, C, T, F]

        E = self.features_encoder(input)  # [B, T, F]
        batch_size, _, F = E.shape

        _, (h_n, c_n) = self.lstm_encoder(E)

        if mask is not None:
            num_spk = mask.sum(dim=1).max().item()
        else:
            if "SET_NUM_SPK" in os.environ:
                num_spk = int(os.environ["SET_NUM_SPK"])
            else:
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
        if len(batch["mel_spec"]) == 0:
            return

        if "mask" in batch and all([x is None for x in batch["mask"]]):
            mask = None
        else:
            mask = torch.stack(batch["mask"]) if "mask" in batch else None  # [batch_size, n_labels]

        mix_duration_sec = torch.stack(batch["mix_duration_sec"])      # [batch_size]

        mel_spec = torch.stack(batch["mel_spec"])              # [batch_size, n_mels, T]
        mel_spec = torch.transpose(mel_spec, 1, 2)                 # [batch_size, T, n_mels]
        mel_spec = mel_spec.unsqueeze(dim=1)                       # [batch_size, 1, T, n_mels]
        log_mel_spec = self.take_log(mel_spec)                     # [batch_size, 1, T, n_mels]

        label = torch.stack(batch["label"])                        # [batch_size, n_spk, T]

        batch_size = label.shape[0]

        mel_spec_length = torch.stack(batch["mel_spec_length"])  # [batch_size]

        input_data = {
            "x": log_mel_spec,
            "label": label,
            "num_spk": label.shape[1],
            "mix_duration_sec": mix_duration_sec,
            "mask": mask,
            "length": mel_spec_length,
            # "filename": batch["filename"],
            "part_id": torch.stack(batch["part_id"])
        }

        # print("=" * 50)
        # print("filename:", input_data["filename"])
        # print("label sum  :", (input_data["label"] > 0.5).long().sum(dim=2)[0])
        # print("label ratio:", (input_data["label"] > 0.5).long().sum(dim=2)[0] / input_data["label"].shape[2])
        # print("=" * 50)

        return input_data

    def create_attr_exist_label(self, mask, attr_exist_prob):
        attr_exist_label = torch.ones_like(attr_exist_prob)
        if mask is None:
            attr_exist_label[:, -1] = 0
        else:
            num_spks = mask.long().sum(dim=1)  # [batch_size]
            # print(f"num_spks: {num_spks}")
            # print(f"label = {label.shape}")
            hlp_arange = torch.arange(attr_exist_prob.shape[1]).repeat(attr_exist_prob.shape[0], 1)  # [batch_size, num_spk + 1]
            hlp_arange = hlp_arange.to(device=num_spks.device)
            attr_exist_label = hlp_arange < num_spks.unsqueeze(dim=1)  # [batch_size, num_spk + 1]
            attr_exist_label = attr_exist_label.float()
        
        return attr_exist_label  # [batch_size, num_spk + 1]

    def calculate_loss(self, input_data, student_model_output, teacher_model_output, batch, weight, *args, **kwargs):
        label = input_data["label"]                  # [batch_size, n_spk, T]
        mask = input_data["mask"]                    # [batch_size, n_label]

        diarization_matrix, attr_exist_prob = student_model_output
        # diarization_matrix: [B, num_spk, T]
        # label: [B, num_spk, T]
        # attr_exist_prob: [B, num_spk + 1]
        
        attr_exist_label = self.create_attr_exist_label(mask, attr_exist_prob)  # [batch_size, num_spk + 1]

        assert abs(diarization_matrix.shape[2] - label.shape[2]) <= 1, f"diar = {diarization_matrix.shape} | label = {label.shape}"
        label = torch.nn.functional.interpolate(label, diarization_matrix.shape[2])
        # print(f"label after = {label.shape}")

        if mask is None:
            diarization_loss = self.pit_bce(diarization_matrix, label)
        else:
            if self.mask_event_types is not None:
                my_mask = torch.zeros_like(mask).to(mask)
                for et in self.mask_event_types["mask_types"]:
                    my_mask[:, et] = 1

                mask &= my_mask

            num_spks = mask.long().sum(dim=1)  # [batch_size]
            diar_losses = []
            for i, (sample_diar_matrix, num_spk, sample_mask, sample_label) in enumerate(zip(
                diarization_matrix, num_spks, mask, label
            )):
                if self.mask_event_types is not None and \
                    num_spk not in self.mask_event_types["avail_num_spks"]:
                        continue
                if num_spk == 0:
                    continue
                # tmp_x = sample_diar_matrix.unsqueeze(dim=0)[:, :num_spk, :]  # [1, num_spk, T]
                # tmp_y = sample_label[sample_mask].unsqueeze(dim=0)  # [1, num_spk, T]
                # print(f"filename = {input_data['filename'][i]}")
                # print(f"sample_mask = {sample_mask}")
                # print(tmp_x.shape, tmp_y.shape)
                # print("-" * 50)
                # for sample_id in range(sample_label.shape[0]):
                #     for t in range(sample_label.shape[1]):
                #         print(int(sample_label[sample_id, t].item() > 0.5), end="")
                #     print()
                # print("-" * 50)
                # for sample_id in range(tmp_y.shape[1]):
                #     for t in range(tmp_y.shape[2]):
                #         print(int(tmp_y[0, sample_id, t].item() > 0.5), end="")
                #     print()
                # print("-" * 50)
                # exit(0)
                sample_diar_loss = self.pit_bce(
                    sample_diar_matrix.unsqueeze(dim=0)[:, :num_spk, :],  # [1, num_spk, T]
                    sample_label[sample_mask].unsqueeze(dim=0),  # [1, num_spk, T]
                )
                diar_losses.append(sample_diar_loss)

            if len(diar_losses) == 0:
                diar_losses.append(torch.tensor(0.0).float())

            diarization_loss = torch.tensor(diar_losses).mean()

        exist_loss = torch.nn.functional.binary_cross_entropy(attr_exist_prob, attr_exist_label)

        total_loss = \
            diarization_loss * self.lambda_diar + \
            exist_loss * self.lambda_exist

        return total_loss

    def validate(self, model_output, batch, input_data, *args, **kwargs):
        diarization_matrix, attr_exist_prob = model_output
        label = input_data["label"]  # [B, num_spk, T]
        mask = input_data["mask"]  # [B, n_labels]

        mix_duration_sec = input_data["mix_duration_sec"]  # [B]

        assert abs(diarization_matrix.shape[2] - label.shape[2]) <= 1
        label = torch.nn.functional.interpolate(label, diarization_matrix.shape[2])  # [B, num_spk, T]

        attr_exist_prob[:, -1] = 0
        diarization_matrix = torch.tensor(median_filter(diarization_matrix.detach().cpu().numpy(), size=(1, 1, self.median_filter_size))).to(device=label.device)

        return {
            "diarization_matrix": diarization_matrix,
            "attr_exist_prob": attr_exist_prob,
            "label": label,
            "mix_duration_sec": mix_duration_sec,
            "mask": mask,
            "part_id": input_data["part_id"],
        }

    def collect_validation_metrics(self, val_steps, dataset):
        val_datasets_list = dataset.get_parts_datasets_list()
        
        val_datasets_part_names = dataset.get_parts_names()
        logs = {}

        for part_id, part_name in enumerate(val_datasets_part_names):
            sum_step_losses = {
                "BCE": 0,
                "DER": 0,
                "n_spk_bce": 0,
                "n_spk_dist": 0,
            }
            sum_step_sizes = 0
            for val_step in val_steps:

                part_mask = val_step["part_id"] == part_id
                if part_mask.long().sum() == 0:
                    continue
                
                print(f"DEBUG", part_mask)

                # val_step_size = len(val_step["label"])
                val_step_size = 0

                attr_exist_label = self.create_attr_exist_label(
                    val_step["mask"][part_mask] if val_step["mask"] is not None else None,
                    val_step["attr_exist_prob"][part_mask]
                )  # [batch_size, num_spk + 1]

                target_n_spks = attr_exist_label.sum(dim=1)  # [batch_size]

                sum_step_losses["n_spk_bce"] += F.binary_cross_entropy(
                    val_step["attr_exist_prob"][part_mask],
                    attr_exist_label
                )

                pred_n_spk = (val_step["attr_exist_prob"][part_mask] > 0.5).long().argmin(dim=1)  # [batch_size]

                sum_step_losses["n_spk_dist"] += abs(target_n_spks - pred_n_spk).sum().item()

                if val_step["mask"] is None:
                    val_step_size = len(val_step["label"][part_mask])

                    sum_step_losses["BCE"] += permutation_invariant_training(
                        val_step["diarization_matrix"][part_mask],
                        val_step["label"][part_mask],
                        torch.nn.functional.binary_cross_entropy,
                        mode="speaker-wise", eval_func="min"
                    )[0].cpu().detach().sum().item()

                    sum_step_losses["DER"] += permutation_invariant_training(
                        (val_step["diarization_matrix"][part_mask] > 0.5).long(),
                        val_step["label"][part_mask].long(),
                        calculate_diarization_error_rate,
                        mode="speaker-wise", eval_func="min"
                    )[0].cpu().detach().sum().item()
                else:
                    if self.mask_event_types is not None:
                        my_mask = torch.zeros_like(val_step["mask"][part_mask]).to(val_step["mask"])
                        for et in self.mask_event_types["mask_types"]:
                            my_mask[:, et] = 1

                        val_step["mask"][part_mask] &= my_mask

                    for sample_diar_matrix, num_spk, sample_mask, sample_label in zip(
                        val_step["diarization_matrix"][part_mask],
                        val_step["mask"][part_mask].long().sum(dim=1),  # [B]
                        val_step["mask"][part_mask],
                        val_step["label"][part_mask]
                    ):
                        if self.mask_event_types is not None and \
                            num_spk not in self.mask_event_types["avail_num_spks"]:
                                continue
                        if num_spk == 0:
                            continue
                        val_step_size += 1
                        sum_step_losses["BCE"] += permutation_invariant_training(
                            sample_diar_matrix.unsqueeze(dim=0)[:, :num_spk, :],  # [1, num_spk, T]
                            sample_label[sample_mask].unsqueeze(dim=0).float(),  # [1, num_spk, T]
                            F.binary_cross_entropy,
                            mode="speaker-wise",
                            eval_func="min"
                        )[0].cpu().detach().sum().item()

                        sum_step_losses["DER"] += permutation_invariant_training(
                            (sample_diar_matrix.unsqueeze(dim=0)[:, :num_spk, :] > 0.5).long(),  # [1, num_spk, T]
                            (sample_label[sample_mask].unsqueeze(dim=0) > 0.5).long(),  # [1, num_spk, T]
                            calculate_diarization_error_rate,
                            mode="speaker-wise",
                            eval_func="min"
                        )[0].cpu().detach().sum().item()

                sum_step_sizes += val_step_size

            for k, v in sum_step_losses.items():
                logs[f"{k}.{part_name}"] = v / (sum_step_sizes + 1e-9)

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


def debug_var_sed(args):
    cfg = OmegaConf.load(args.config)
    cfg.model["exp_dir"] = os.path.dirname(args.config)
    model = load_class_by_config(cfg.model)
    print(model)
    batch = next(iter(model.train_dataloader()))
    model.training_step(batch, 0)
    model.validation_step(batch, 0)
    model.on_validation_epoch_end()


def main(args):
    cfg = OmegaConf.load(args.config)
    cfg.model["exp_dir"] = os.path.dirname(args.config)
    model = load_class_by_config(cfg.model)
    print(model)
    
    # ts = []
    # from tqdm import tqdm
    # import matplotlib.pyplot as plt
    # for batch in tqdm(model.train_dataloader()):
    #     ts += torch.stack(batch["overlap"]).tolist()
    # plt.cla()
    # plt.clf()
    # plt.hist(ts)
    # plt.tight_layout()
    # plt.savefig("tmp2.png")

    # batch = next(iter(model.val_dataloader()))
    # model.predict_step(batch, 0)
    # model.training_step(batch, 0)
    from tqdm import tqdm
    for i, batch in tqdm(enumerate(model.val_dataloader())):
        model.validation_step(batch, i)
        # if i > 50:
        #     break

    # model.validation_step(batch, 0)
    model.on_validation_epoch_end()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
    # debug_var_sed(args)
    print("OK", flush=True)
