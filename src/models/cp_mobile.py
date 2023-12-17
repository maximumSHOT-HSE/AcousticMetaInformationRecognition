import pytorch_lightning as pl
from src.models.mel import AugmentMelSTFT
import torch.nn as nn
from src.utils import load_class_by_config
import torch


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
                # average pooling required for shortcut
                self.shortcut = nn.Sequential(
                    nn.AvgPool2d(
                        kernel_size=self.config.shortcut.kernel_size,
                        stride=self.config.shortcut.stride,
                        padding=self.config.shortcut.padding
                    )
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
        print("==============ENCODER==============")
        print(x.shape)
        for block in self.blocks:
            x = block(x)
            print(x.shape)
        print("==============ENCODER==============")
        return x


class CPMobile(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.preprocessor = load_class_by_config(config.preprocessor)
        self.subsampling = load_class_by_config(config.subsampling)
        self.encoder = load_class_by_config(config.encoder)

    def forward(self, x):
        print(x.shape)
        x = self.preprocessor(x)
        print(x.shape)
        x = self.subsampling(x)
        print(x.shape)
        x = self.encoder(x)
        print(x.shape)
        return x

    # def configure_optimizers(self):
    #     """
    #     This is the way pytorch lightening requires optimizers and learning rate schedulers to be defined.
    #     The specified items are used automatically in the optimization loop (no need to call optimizer.step() yourself).
    #     :return: dict containing optimizer and learning rate scheduler
    #     """
    #     optimizer = torch.optim.Adam(self.parameters(), lr=self.config.lr, weight_decay=self.config.weight_decay)
    #     schedule_lambda = \
    #         exp_warmup_linear_down(self.config.warm_up_len, self.config.ramp_down_len, self.config.ramp_down_start,
    #                                self.config.last_lr_value)
    #     lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule_lambda)
    #     return {
    #         'optimizer': optimizer,
    #         'lr_scheduler': lr_scheduler
    #     }

    # def training_step(self, train_batch, batch_idx):
    #     """
    #     :param train_batch: contains one batch from train dataloader
    #     :param batch_idx
    #     :return: a dict containing at least loss that is used to update model parameters, can also contain
    #                 other items that can be processed in 'training_epoch_end' to log other metrics than loss
    #     """
    #     x, file, labels, devices, cities, teacher_logits = train_batch
    #     x = self.mel_forward(x)  # we convert the raw audio signals into log mel spectrograms

    #     if self.config.mixstyle_p > 0:
    #         # frequency mixstyle
    #         x = mixstyle(x, self.config.mixstyle_p, self.config.mixstyle_alpha)

    #     y_hat = self.model(x)
    #     samples_loss = F.cross_entropy(y_hat, labels, reduction="none")
    #     label_loss = samples_loss.mean()

    #     # Temperature adjusted probabilities of teacher and student
    #     with torch.cuda.amp.autocast():
    #         y_hat_soft = F.log_softmax(y_hat / self.config.temperature, dim=-1)

    #     kd_loss = self.kl_div_loss(y_hat_soft, teacher_logits).mean()
    #     kd_loss = kd_loss * (self.config.temperature ** 2)
    #     loss = self.config.kd_lambda * label_loss + (1 - self.config.kd_lambda) * kd_loss

    #     results = {"loss": loss, "label_loss": label_loss * self.config.kd_lambda,
    #                "kd_loss": kd_loss * (1 - self.config.kd_lambda)}

    #     return results

    # def validation_step(self, val_batch, batch_idx):
    #     x, files, labels, devices, cities = val_batch
    #     x = self.mel_forward(x)
    #     y_hat = self.model(x)
    #     samples_loss = F.cross_entropy(y_hat, labels, reduction="none")
    #     loss = samples_loss.mean()

    #     # for computing accuracy
    #     _, preds = torch.max(y_hat, dim=1)
    #     n_correct_pred_per_sample = (preds == labels)
    #     n_correct_pred = n_correct_pred_per_sample.sum()

    #     dev_names = [d.rsplit("-", 1)[1][:-4] for d in files]
    #     results = {'val_loss': loss, "n_correct_pred": n_correct_pred, "n_pred": len(labels)}

    #     # log metric per device and scene
    #     for d in self.device_ids:
    #         results["devloss." + d] = torch.as_tensor(0., device=self.device)
    #         results["devcnt." + d] = torch.as_tensor(0., device=self.device)
    #         results["devn_correct." + d] = torch.as_tensor(0., device=self.device)
    #     for i, d in enumerate(dev_names):
    #         results["devloss." + d] = results["devloss." + d] + samples_loss[i]
    #         results["devn_correct." + d] = results["devn_correct." + d] + n_correct_pred_per_sample[i]
    #         results["devcnt." + d] = results["devcnt." + d] + 1

    #     for l in self.label_ids:
    #         results["lblloss." + l] = torch.as_tensor(0., device=self.device)
    #         results["lblcnt." + l] = torch.as_tensor(0., device=self.device)
    #         results["lbln_correct." + l] = torch.as_tensor(0., device=self.device)
    #     for i, l in enumerate(labels):
    #         results["lblloss." + self.label_ids[l]] = results["lblloss." + self.label_ids[l]] + samples_loss[i]
    #         results["lbln_correct." + self.label_ids[l]] = \
    #             results["lbln_correct." + self.label_ids[l]] + n_correct_pred_per_sample[i]
    #         results["lblcnt." + self.label_ids[l]] = results["lblcnt." + self.label_ids[l]] + 1
    #     return results
