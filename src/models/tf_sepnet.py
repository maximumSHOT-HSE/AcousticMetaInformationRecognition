import pytorch_lightning as pl
from src.models.mel import AugmentMelSTFT
import torch.nn as nn
from src.utils import load_class_by_config
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)
from pl_bolts.optimizers.lr_scheduler import LinearWarmupCosineAnnealingLR


class ShuffleLayer(nn.Module):
    def __init__(self, group=10):
        super().__init__()
        self.group = group

    def forward(self, x):
        b, c, f, t = x.data.size()
        assert c % self.group == 0
        group_channels = c // self.group

        x = x.reshape(b, group_channels, self.group, f, t)
        x = x.permute(0, 2, 1, 3, 4)
        x = x.reshape(b, c, f, t)
        return x


class TfSepConv(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        
        self.in_channels = round(self.config.in_channels_multiplier * self.config.base_channels)
        self.out_channels = round(self.config.out_channels_multiplier * self.config.base_channels)
        self.need_pre_pointwise_conv = self.in_channels != self.out_channels
        
        if self.need_pre_pointwise_conv:
            self.pre_pointwise_conv = nn.Sequential(
                nn.Conv2d(
                    in_channels=self.in_channels,
                    out_channels=self.out_channels,
                    kernel_size=1
                ),
                nn.BatchNorm2d(self.out_channels),
                nn.ReLU()
            )
        
        if self.config.shuffle:
            self.shuffle_layer = ShuffleLayer(group=self.out_channels // 4)
            
        self.freq_dw_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=self.out_channels // 2,
                out_channels=self.out_channels // 2,
                kernel_size=(3, 1),
                padding=(1, 0),
                groups=self.out_channels // 2
            ),
            nn.BatchNorm2d(self.out_channels // 2),
            nn.ReLU()
        )
        self.freq_pw_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=self.out_channels // 2,
                out_channels=self.out_channels // 2,
                kernel_size=1
            ),
            nn.BatchNorm2d(self.out_channels // 2),
            nn.ReLU()
        )
        
        self.temp_dw_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=self.out_channels // 2,
                out_channels=self.out_channels // 2,
                kernel_size=(1, 3),
                padding=(0, 1),
                groups=self.out_channels // 2
            ),
            nn.BatchNorm2d(self.out_channels // 2),
            nn.ReLU()
        )
        self.temp_pw_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=self.out_channels // 2,
                out_channels=self.out_channels // 2,
                kernel_size=1
            ),
            nn.BatchNorm2d(self.out_channels // 2),
            nn.ReLU()
        )
        
        self.dropout = nn.Dropout(p=self.config.dropout_rate)
        
    def forward(self, x):
        if self.need_pre_pointwise_conv:
            x = self.pre_pointwise_conv(x)
        if self.config.shuffle:
            x = self.shuffle_layer(x)

        freq_x, temp_x = torch.split(x, self.out_channels // 2, dim=1)  # split by channels
        freq_x_id, temp_x_id = freq_x, temp_x
        
        # freq branch
        freq_x = self.freq_dw_conv(freq_x)
        freq_x = torch.mean(freq_x, dim=2, keepdim=True)  # [B, C, 1, T]
        freq_x = self.freq_pw_conv(freq_x)
        freq_x = self.dropout(freq_x)
        freq_x = freq_x + freq_x_id

        # temp branch
        temp_x = self.temp_dw_conv(temp_x)
        temp_x = torch.mean(temp_x, dim=3, keepdim=True)  # [B, C, F, 1]
        temp_x = self.temp_pw_conv(temp_x)
        temp_x = self.dropout(temp_x)
        temp_x = temp_x + temp_x_id

        x = torch.cat((freq_x, temp_x), dim=1)

        return x


class TfSepNetSubsampling(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.conv = nn.Conv2d(
            in_channels=1,
            out_channels=2 * self.config.base_channels,
            kernel_size=self.config.kernel_size,
            stride=self.config.stride,
            bias=self.config.bias,
            padding=self.config.padding
        )

    def forward(self, x):
        return self.conv(x)
    

class TfSepNetPooling(nn.Module):
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.pool = nn.MaxPool2d(
            kernel_size=self.config.kernel_size,
            stride=self.config.stride
        )

    def forward(self, x):
        print(f"max pool")
        print(x.shape)
        x = self.pool(x)
        print(x.shape)
        return x


class TfSepNetEncoder(nn.Module):
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.blocks = nn.ModuleList([
            load_class_by_config(block_config)
            for block_config in self.config.blocks
        ])

    def forward(self, x):
        print(f"== ENCODER BEGIN ==")
        print(f"input.shape = {x.shape}")
        for block in self.blocks:
            x = block(x)
            print(f"block = {block} -> {x.shape}")
        print(f"== ENCODER END ==")
        return x


class TfSepNet(pl.LightningModule):

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.preprocessor = load_class_by_config(config.preprocessor)
        self.encoder = load_class_by_config(config.encoder)
        self.head = load_class_by_config(config.head)

        self.label_ids = config.label_ids
        print(f"labels = {self.label_ids}", flush=True)

        self.train_steps = []
        self.validation_steps = []

    def forward(self, x):
        x = self.preprocessor(x)
        x = self.encoder(x)
        x = self.head(x)
        return x

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(), 
            lr=self.config.optimizer.lr,
            weight_decay=self.config.optimizer.weight_decay
        )
        lr_scheduler = LinearWarmupCosineAnnealingLR(
            optimizer=optimizer,
            **self.config.lr_scheduler
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": lr_scheduler
        }

    def training_step(self, train_batch, batch_idx):
        x, files, labels, devices, cities = train_batch
        y_hat = self.forward(x)
        label_loss = F.cross_entropy(y_hat, labels)
        data = {
            "loss": label_loss
        }
        self.train_steps.append(data)
        return data
    
    def on_train_epoch_end(self):
        avg_loss = torch.stack([x['loss'] for x in self.train_steps]).mean()
        self.log_dict({'loss/train': avg_loss})
        self.train_steps = []

    def validation_step(self, val_batch, batch_idx):
        x, files, labels, devices, cities = val_batch
        y_hat = self.forward(x)
        samples_loss = F.cross_entropy(y_hat, labels, reduction="none")

        _, preds = torch.max(y_hat, dim=1)
        
        results = {
            "labels": labels.detach().cpu().reshape(-1),
            "preds": preds.detach().cpu().reshape(-1),
            "losses": samples_loss.detach().cpu().reshape(-1)
        }

        self.validation_steps.append(results)

        return results

    def on_validation_epoch_end(self):
        labels = torch.cat([x["labels"] for x in self.validation_steps])
        preds = torch.cat([x["preds"] for x in self.validation_steps])
        losses = torch.cat([x["losses"] for x in self.validation_steps])
        
        logs = {
            "loss": losses.mean().item(),
            "accuracy_score": accuracy_score(y_true=labels, y_pred=preds),
            "f1_score": f1_score(y_true=labels, y_pred=preds, average="macro"),
            "precision_score": precision_score(y_true=labels, y_pred=preds, average="macro"),
            "recall_score": recall_score(y_true=labels, y_pred=preds, average="macro")
        }
        
        for i, l in enumerate(self.label_ids):
            y_true = (labels == i).long()
            y_pred = (preds == i).long()

            logs[f"{l}.accuracy_score"] = accuracy_score(y_true=y_true, y_pred=y_pred)
            logs[f"{l}.f1_score"] = f1_score(y_true=y_true, y_pred=y_pred)
            logs[f"{l}.precision_score"] = precision_score(y_true=y_true, y_pred=y_pred)
            logs[f"{l}.recall_score"] = recall_score(y_true=y_true, y_pred=y_pred)

        self.log_dict(logs)
        self.validation_steps = []
