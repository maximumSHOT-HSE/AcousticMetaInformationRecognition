import pytorch_lightning as pl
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


class CPMobile(pl.LightningModule):
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.preprocessor = load_class_by_config(config.preprocessor)
        self.subsampling = load_class_by_config(config.subsampling)
        self.encoder = load_class_by_config(config.encoder)
        self.head = load_class_by_config(config.head)
        
        self.device_ids = ['a', 'b', 'c', 's1', 's2', 's3', 's4', 's5', 's6']
        self.label_ids = ['airport', 'bus', 'metro', 'metro_station', 'park', 'public_square', 'shopping_mall',
                          'street_pedestrian', 'street_traffic', 'tram']
        # categorization of devices into 'real', 'seen' and 'unseen'
        self.device_groups = {'a': "real", 'b': "real", 'c': "real",
                              's1': "seen", 's2': "seen", 's3': "seen",
                              's4': "unseen", 's5': "unseen", 's6': "unseen"}

        self.train_steps = []
        self.validation_steps = []

    def forward(self, x):
        x = self.preprocessor(x)
        x = self.subsampling(x)
        x = self.encoder(x)
        x = self.head(x)
        return x

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(), 
            lr=self.config.optimizer.lr,
            weight_decay=self.config.optimizer.weight_decay
        )
        return {
            'optimizer': optimizer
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
        loss = samples_loss.mean()

        # for computing accuracy
        _, preds = torch.max(y_hat, dim=1)
        n_correct_pred_per_sample = (preds == labels)
        n_correct_pred = n_correct_pred_per_sample.sum()

        dev_names = [d.rsplit("-", 1)[1][:-4] for d in files]
        results = {'val_loss': loss, "n_correct_pred": n_correct_pred, "n_pred": len(labels)}

        # log metric per device and scene
        for d in self.device_ids:
            results["devloss." + d] = torch.as_tensor(0., device=self.device)
            results["devcnt." + d] = torch.as_tensor(0., device=self.device)
            results["devn_correct." + d] = torch.as_tensor(0., device=self.device)
        for i, d in enumerate(dev_names):
            results["devloss." + d] = results["devloss." + d] + samples_loss[i]
            results["devn_correct." + d] = results["devn_correct." + d] + n_correct_pred_per_sample[i]
            results["devcnt." + d] = results["devcnt." + d] + 1

        for l in self.label_ids:
            results["lblloss." + l] = torch.as_tensor(0., device=self.device)
            results["lblcnt." + l] = torch.as_tensor(0., device=self.device)
            results["lbln_correct." + l] = torch.as_tensor(0., device=self.device)
        for i, l in enumerate(labels):
            results["lblloss." + self.label_ids[l]] = results["lblloss." + self.label_ids[l]] + samples_loss[i]
            results["lbln_correct." + self.label_ids[l]] = \
                results["lbln_correct." + self.label_ids[l]] + n_correct_pred_per_sample[i]
            results["lblcnt." + self.label_ids[l]] = results["lblcnt." + self.label_ids[l]] + 1
        
        self.validation_steps.append(results)

        return results

    def on_validation_epoch_end(self):
        outputs = self.validation_steps
        
        avg_loss = torch.stack([x['val_loss'] for x in outputs]).mean()
        val_acc = sum([x['n_correct_pred'] for x in outputs]) * 1.0 / sum(x['n_pred'] for x in outputs)

        logs = {'val_acc': val_acc, 'val_loss': avg_loss}

        # log metric per device and scene
        for d in self.device_ids:
            dev_loss = torch.stack([x["devloss." + d] for x in outputs]).sum()
            dev_cnt = torch.stack([x["devcnt." + d] for x in outputs]).sum()
            dev_corrct = torch.stack([x["devn_correct." + d] for x in outputs]).sum()
            logs["vloss." + d] = dev_loss / dev_cnt
            logs["vacc." + d] = dev_corrct / dev_cnt
            logs["vcnt." + d] = dev_cnt
            # device groups
            logs["acc." + self.device_groups[d]] = logs.get("acc." + self.device_groups[d], 0.) + dev_corrct
            logs["count." + self.device_groups[d]] = logs.get("count." + self.device_groups[d], 0.) + dev_cnt
            logs["lloss." + self.device_groups[d]] = logs.get("lloss." + self.device_groups[d], 0.) + dev_loss

        for d in set(self.device_groups.values()):
            logs["acc." + d] = logs["acc." + d] / logs["count." + d]
            logs["lloss." + d] = logs["lloss." + d] / logs["count." + d]

        for l in self.label_ids:
            lbl_loss = torch.stack([x["lblloss." + l] for x in outputs]).sum()
            lbl_cnt = torch.stack([x["lblcnt." + l] for x in outputs]).sum()
            lbl_corrct = torch.stack([x["lbln_correct." + l] for x in outputs]).sum()
            logs["vloss." + l] = lbl_loss / lbl_cnt
            logs["vacc." + l] = lbl_corrct / lbl_cnt
            logs["vcnt." + l] = lbl_cnt

        logs["macro_avg_acc"] = torch.mean(torch.stack([logs["vacc." + l] for l in self.label_ids]))
        self.log_dict(logs)

        self.validation_steps = []
