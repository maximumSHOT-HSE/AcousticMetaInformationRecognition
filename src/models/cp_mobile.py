from src.models.mel import AugmentMelSTFT
import torch.nn as nn
from src.utils import load_class_by_config
import torch
import torch.nn.functional as F


class GRN(nn.Module):
    """
    global response normalization as introduced in https://arxiv.org/pdf/2301.00808.pdf
    """

    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1))
        self.beta = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        gx = torch.norm(x, p=2, dim=(2, 3), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)

        x = self.gamma * (x * nx) + self.beta + x
        return x


class CPMobileBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        exp_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=self.config.in_channels,
                out_channels=self.config.exp_channels,
                kernel_size=self.config.exp_conv.kernel_size,
                stride=self.config.exp_conv.stride
            ),
            nn.BatchNorm2d(self.config.exp_channels),
            nn.ReLU()
        )
        
        depth_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=self.config.exp_channels,
                out_channels=self.config.exp_channels,
                kernel_size=self.config.depth_conv.kernel_size,
                stride=self.config.depth_conv.stride,
                padding=self.config.depth_conv.padding,
                groups=self.config.exp_channels
            ),
            nn.BatchNorm2d(self.config.exp_channels),
            nn.ReLU()
        )
        
        proj_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=self.config.exp_channels,
                out_channels=self.config.out_channels,
                kernel_size=self.config.proj_conv.kernel_size,
                stride=self.config.proj_conv.stride
            ),
            nn.BatchNorm2d(self.config.out_channels),
            nn.ReLU()
        )

        self.after_block_norm = GRN()
        self.after_block_activation = nn.ReLU()

        if "shortcut" in self.config:
            self.use_shortcut = True
            if self.config.shortcut.type == "id":
                self.shortcut = nn.Sequential()
            elif self.config.shortcut.type == "avg":
                self.shortcut = nn.AvgPool2d(
                    kernel_size=self.config.shortcut.kernel_size,
                    stride=self.config.shortcut.stride,
                    padding=self.config.shortcut.padding
                )
            else:
                raise AttributeError(f"Can not recognize shortcut type. Found = {self.config.shortcut.type}")
        else:
            self.use_shortcut = False

        self.block = nn.Sequential(
            exp_conv,
            depth_conv,
            proj_conv
        )

    def forward(self, x):
        if self.use_shortcut:
            x = self.block(x) + self.shortcut(x)
        else:
            x = self.block(x)
        x = self.after_block_norm(x)
        x = self.after_block_activation(x)
        return x


class CPMobileEncoder(nn.Module):
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.blocks = nn.ModuleList([
            load_class_by_config(block_config)
            for block_config in self.config.blocks
        ])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class CPMobile(nn.Module):

    def __init__(
        self,
        label_ids,
        subsampling,
        encoder,
        head
    ):
        super().__init__()
        self.subsampling = load_class_by_config(subsampling)
        self.encoder = load_class_by_config(encoder)
        self.head = load_class_by_config(head)

        self.label_ids = label_ids

        self.train_steps = []
        self.validation_steps = []

    def forward(self, log_mel_spec):
        # log_mel_spec: [batch_size, n_mels, T_in]
        log_mel_spec = log_mel_spec.unsqueeze(dim=1)  # [batch_size, 1, n_mels, T_in]
        log_mel_spec = self.subsampling(log_mel_spec)
        log_mel_spec = self.encoder(log_mel_spec)
        log_mel_spec = self.head(log_mel_spec)
        return log_mel_spec

    # def configure_optimizers(self):
    #     optimizer = torch.optim.AdamW(
    #         self.parameters(), 
    #         lr=self.config.optimizer.lr,
    #         weight_decay=self.config.optimizer.weight_decay
    #     )
    #     return {
    #         'optimizer': optimizer
    #     }

    # def training_step(self, train_batch, batch_idx):
    #     x, files, labels, devices, cities = train_batch
    #     y_hat = self.forward(x)
    #     label_loss = F.cross_entropy(y_hat, labels)
    #     data = {
    #         "loss": label_loss
    #     }
    #     self.train_steps.append(data)
    #     return data
    
    # def on_train_epoch_end(self):
    #     avg_loss = torch.stack([x['loss'] for x in self.train_steps]).mean()
    #     self.log_dict({'loss/train': avg_loss})
    #     self.train_steps = []

    # def predict_step(self, batch, batch_idx: int, dataloader_idx: int = None):
    #     x, files, labels, devices, cities = batch
    #     y_hat = self.forward(x)
    #     return y_hat.detach().cpu()

    # def validation_step(self, val_batch, batch_idx):
    #     x, files, labels, devices, cities = val_batch
    #     y_hat = self.forward(x)
    #     samples_loss = F.cross_entropy(y_hat, labels, reduction="none")

    #     _, preds = torch.max(y_hat, dim=1)
        
    #     results = {
    #         "labels": labels.detach().cpu().reshape(-1),
    #         "preds": preds.detach().cpu().reshape(-1),
    #         "losses": samples_loss.detach().cpu().reshape(-1)
    #     }

    #     self.validation_steps.append(results)

    #     return results

    # def on_validation_epoch_end(self):
    #     labels = torch.cat([x["labels"] for x in self.validation_steps])
    #     preds = torch.cat([x["preds"] for x in self.validation_steps])
    #     losses = torch.cat([x["losses"] for x in self.validation_steps])
        
    #     logs = {
    #         "loss": losses.mean().item(),
    #         "accuracy_score": accuracy_score(y_true=labels, y_pred=preds),
    #         "f1_score": f1_score(y_true=labels, y_pred=preds, average="macro"),
    #         "precision_score": precision_score(y_true=labels, y_pred=preds, average="macro"),
    #         "recall_score": recall_score(y_true=labels, y_pred=preds, average="macro")
    #     }
        
    #     for i, l in enumerate(self.label_ids):
    #         y_true = (labels == i).long()
    #         y_pred = (preds == i).long()

    #         logs[f"{l}.accuracy_score"] = accuracy_score(y_true=y_true, y_pred=y_pred)
    #         logs[f"{l}.f1_score"] = f1_score(y_true=y_true, y_pred=y_pred)
    #         logs[f"{l}.precision_score"] = precision_score(y_true=y_true, y_pred=y_pred)
    #         logs[f"{l}.recall_score"] = recall_score(y_true=y_true, y_pred=y_pred)

    #     self.log_dict(logs)
    #     self.validation_steps = []
