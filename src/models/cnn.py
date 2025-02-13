import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
from src.utils import calculate_number_of_parameters
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
import numpy as np
from src.data.augs import mixstyle
from torchaudio.transforms import AmplitudeToDB
from collections import defaultdict
import os
import pandas as pd
import json
import argparse
from omegaconf import OmegaConf
from src.utils import load_class_by_args, load_class_by_config


class GLU(nn.Module):
    def __init__(self, input_num):
        super(GLU, self).__init__()
        self.sigmoid = nn.Sigmoid()
        self.linear = nn.Linear(input_num, input_num)

    def forward(self, x):
        lin = self.linear(x.permute(0, 2, 3, 1))
        lin = lin.permute(0, 3, 1, 2)
        sig = self.sigmoid(x)
        res = lin * sig
        return res


class ContextGating(nn.Module):
    def __init__(self, input_num):
        super(ContextGating, self).__init__()
        self.sigmoid = nn.Sigmoid()
        self.linear = nn.Linear(input_num, input_num)

    def forward(self, x):
        lin = self.linear(x.permute(0, 2, 3, 1))
        lin = lin.permute(0, 3, 1, 2)
        sig = self.sigmoid(lin)
        res = x * sig
        return res


class CNN(nn.Module):
    def __init__(
        self,
        n_in_channel,
        activation="Relu",
        conv_dropout=0,
        kernel_size=[3, 3, 3],
        nb_filters=[64, 64, 64],
        pooling=[(1, 4), (1, 4), (1, 4)],
        normalization="batch",
        freeze: bool = False,
        adapters: list = None,
    ):
        super(CNN, self).__init__()

        pooling = [(x[0], x[1]) for x in pooling]

        self.nb_filters = nb_filters
        cnn = nn.ModuleList()
        # cnn = nn.Sequential()

        def conv(i, normalization="batch", dropout=None, activ="relu"):
            nIn = n_in_channel if i == 0 else nb_filters[i - 1]
            nOut = nb_filters[i]
            block = nn.Sequential()
            block.add_module(
                "conv{0}".format(i),
                nn.Conv2d(nIn, nOut, kernel_size[i], 1, 1),
            )
            if normalization == "batch":
                block.add_module(
                    "batchnorm{0}".format(i),
                    nn.BatchNorm2d(nOut, eps=0.001, momentum=0.99),
                )
            elif normalization == "layer":
                block.add_module("layernorm{0}".format(i), nn.GroupNorm(1, nOut))

            if activ.lower() == "leakyrelu":
                block.add_module("relu{0}".format(i), nn.LeakyReLU(0.2))
            elif activ.lower() == "relu":
                block.add_module("relu{0}".format(i), nn.ReLU())
            elif activ.lower() == "glu":
                block.add_module("glu{0}".format(i), GLU(nOut))
            elif activ.lower() == "cg":
                block.add_module("cg{0}".format(i), ContextGating(nOut))

            if dropout is not None:
                block.add_module("dropout{0}".format(i), nn.Dropout(dropout))
                
            return block

        # 128x862x64
        for i in range(len(nb_filters)):
            block = conv(i, normalization=normalization, dropout=conv_dropout, activ=activation)
            # conv(i, normalization=normalization, dropout=conv_dropout, activ=activation)
            block.add_module(
                "pooling{0}".format(i), nn.AvgPool2d(pooling[i])
            )  # bs x tframe x mels
            cnn.append(block)

        self.cnn = cnn
        
        self.freeze = freeze
        if self.freeze:
            print(f"FREEZE CNN MODEL")
            self.eval()
            for param in self.parameters():
                param.requires_grad = False

        self.adapters = None
        if adapters is not None:
            self.adapters = nn.ModuleList([
                load_class_by_args(adapter_cfg)
                for adapter_cfg in adapters
            ])
            assert len(self.cnn) == len(self.adapters)
        
        print("=" * 100)
        for name, param in self.named_parameters():
            if param.requires_grad:
                print(name)
        print("=" * 100)

    def forward(self, x=None, *args, **kwargs):
        if self.freeze:
            self.eval()
            self.adapters.train()

        """
        Forward step of the CNN module

        Args:
            x (Tensor): input batch of size (batch_size, n_channels, n_frames, n_freq)

        Returns:
            Tensor: batch embedded
        """
        # conv features
        # x = self.cnn(x)
        result = {}
        for i, block in enumerate(self.cnn):
            z = x

            y = block(x)
            if x.shape == y.shape:
                x = x + y
            else:
                x = y

            if self.adapters is not None:
                A = self.adapters[i](z)
                if os.environ.get("DEBUG", False):
                    print(f"apply adapter, z = {z.shape}, A = {A.shape}, x = {x.shape}")
                x = x + A

            result[f"x_{i}"] = x

        result["x"] = x
        return result


class CNNClassifier(nn.Module):

    def __init__(
        self,
        n_labels: int = 10,
        use_embeddings: bool = False,
        use_log_mel_spec_derivative_over_time: bool = False,
        channels: List[int] = None,
        kernel_size: List[int] = None,
        avg_kernel_size: List[List[int]] = None,
        freeze: bool = False,
        augs: dict = {},
        normalization: str = "batch",
        pooling=[],
        input_name: str = None,
    ):
        super().__init__()
        
        self.n_labels = n_labels
        self.use_embeddings = use_embeddings
        self.use_log_mel_spec_derivative_over_time = use_log_mel_spec_derivative_over_time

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

        self.attn_fc = nn.Sequential(nn.Linear(channels[-1], channels[-1]), nn.Softmax(dim=1))  # 1 is the time axis
        self.fc = nn.Linear(channels[-1], n_labels)
        
        self.freeze = freeze
        if self.freeze:
            print(f"FREEZE CNN CLASSIFIER MODEL")
            self.eval()
            for param in self.parameters():
                param.requires_grad = False
                
        self.augs = augs
        self.input_name = input_name

    def forward(self, x: torch.tensor = None, *args, **kwargs) -> torch.tensor:
        if self.freeze:
            self.eval()

        """
        x: tensor of shape [batch_size, C, T, F]
        """
        
        if self.input_name is not None:
            x = kwargs[self.input_name]

        x = self.pool(x)

        x = self.cnn(x)["x"]  # [batch_size, C, T, F]
        x = x.mean(dim=-1)    # [batch_size, C, T]

        strong_pred = x  # [batch_size, F, T]
        
        # self attention for weak predictions
        attn = self.attn_fc(torch.transpose(strong_pred, 1, 2))  # [batch_size, T, F]
        attn = torch.permute(attn, (0, 2, 1))  # [batch_size, F, T]
        weak_pred_logits = (strong_pred * attn).sum(dim=2)  # [batch_size, F]
        
        weak_pred_logits = self.fc(weak_pred_logits)  # [batch_size, n_labels]

        return weak_pred_logits  # [batch_size, n_labels]

    def take_log(self, mels):
       return (mels + 1e-5).log()

    def prepare_input_data(self, batch, *args, **kwargs):
        if len(batch["mel_spec"]) == 0:
            return

        mel_spec = torch.stack(batch["mel_spec"])   # [batch_size, n_mels, T]
        log_mel_spec = self.take_log(mel_spec)      # [batch_size, n_mels, T]

        if self.training and "mixstyle" in self.augs and np.random.uniform(0, 1) < self.augs.mixstyle.p:
            log_mel_spec = mixstyle(
                log_mel_spec,
                alpha=self.augs.mixstyle.alpha,
                eps=self.augs.mixstyle.eps
            )
            
        log_mel_spec = torch.transpose(log_mel_spec, 1, 2)  # [batch_size, T, n_mels]
        log_mel_spec = log_mel_spec.unsqueeze(dim=1)        # [batch_size, 1, T, n_mels]
        
        log_mel_spec = log_mel_spec.to(dtype=next(self.parameters()).dtype)

        return {
            "x": log_mel_spec,
            "label": torch.stack(batch["label"])
        }

    def calculate_loss(
        self,
        input_data,
        student_model_output,
        teacher_model_output,
        distillation_model_output,
        batch,
        weight,
        distillation_weight,
        *args, **kwargs
    ):
        label = input_data["label"]         # [batch_size]
        if label.shape[0] == 0:
            return torch.tensor(0.0)
        if distillation_model_output is None:
            mask_labeled = label >= 0
            loss = F.cross_entropy(student_model_output[mask_labeled], label[mask_labeled])
            mean_teacher_loss = F.mse_loss(F.softmax(student_model_output, dim=1), F.softmax(teacher_model_output, dim=1))
            loss += mean_teacher_loss * weight
            return loss
        else:
            loss = F.mse_loss(F.softmax(student_model_output, dim=1), F.softmax(distillation_model_output, dim=1)) * distillation_weight
            return loss

    def calculate_distillation_loss(self, student_model_output, teacher_model_output):
        student_weak_pred = student_model_output
        teacher_weak_pred  = teacher_model_output
        return F.mse_loss(input=F.softmax(student_weak_pred, dim=-1), target=F.softmax(teacher_weak_pred, dim=-1))

    def validate(self, model_output, batch, *args, **kwargs):
        label = torch.stack(batch["label"])         # [batch_size]
        weak_pred_logits = model_output  # [batch_size, n_labels]
        samples_loss = F.cross_entropy(weak_pred_logits, label, reduction="none")
        _, preds = torch.max(weak_pred_logits, dim=1)  # [batch_size]
        return {
            "labels": label.detach().cpu().reshape(-1),
            "preds": preds.detach().cpu().reshape(-1),
            "losses": samples_loss.detach().cpu().reshape(-1),
            "weak_pred_logits": weak_pred_logits.detach().cpu()
        }
    
    def collect_validation_metrics(self, val_steps, *args, **kwargs):
        labels = torch.cat([x["labels"] for x in val_steps])
        preds = torch.cat([x["preds"] for x in val_steps])
        losses = torch.cat([x["losses"] for x in val_steps])
        
        logs = {
            "tot_loss": losses.mean().item(),
            "tot_accuracy_score": accuracy_score(y_true=labels, y_pred=preds),
            "tot_f1_score": f1_score(y_true=labels, y_pred=preds, average="macro"),
            "tot_precision_score": precision_score(y_true=labels, y_pred=preds, average="macro"),
            "tot_recall_score": recall_score(y_true=labels, y_pred=preds, average="macro")
        }
        
        return logs

    def predict(self, model_output, batch, *args, **kwargs):
        result = self.validate(model_output=model_output, batch=batch, *args, **kwargs)
        result["filename"] = batch["filename"]
        return result

    def post_process_predictions(self, dataset_id, dataset, predictions, inference_dir, *args, **kwargs):
        metrics = self.collect_validation_metrics(predictions, dataset)
        metrics_path = os.path.join(inference_dir, f"metrics.{dataset_id}.json")
        with open(metrics_path, "w") as fd:
            json.dump(metrics, fd, indent=2)

        predictions_tsv_path = os.path.join(inference_dir, f"predictions.{dataset_id}.tsv")
        data = defaultdict(list)
        for i, pred_batch in enumerate(predictions):
            if i == 0:
                print(pred_batch)
                
            data["filename"] += pred_batch["filename"]
            data["labels"] += pred_batch["labels"].tolist()
            data["weak_pred_logits"] += pred_batch["weak_pred_logits"].tolist()
        
        df = pd.DataFrame.from_dict(data)
        print(df)
        df.to_csv(predictions_tsv_path, sep="\t", index=False)



def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser.parse_args()


def main(args):
    cfg = OmegaConf.load(args.config)
    cfg.model["exp_dir"] = os.path.dirname(args.config)
    model = load_class_by_config(cfg.model)
    print(model)

    batch = next(iter(model.val_dataloader()))
    # model.predict_step(batch, 0)
    model.training_step(batch, 0)
    # model.validation_step(batch, 0)
    # model.on_validation_epoch_end()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
    print("OK", flush=True)
