from src.models.mel import AugmentMelSTFT
import torch.nn as nn
from src.utils import load_class_by_config
import torch
import torch.nn.functional as F
from src.utils import calculate_number_of_parameters


def initialize_weights(m):
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode="fan_out")
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, 0, 0.01)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class CPMobileBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        exp_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=self.config.in_channels,
                out_channels=self.config.exp_channels,
                kernel_size=self.config.exp_conv.kernel_size,
                stride=self.config.exp_conv.stride,
                bias=False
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
                groups=self.config.exp_channels,
                bias=False
            ),
            nn.BatchNorm2d(self.config.exp_channels),
            nn.ReLU()
        )
        
        proj_conv = nn.Sequential(
            nn.Conv2d(
                in_channels=self.config.exp_channels,
                out_channels=self.config.out_channels,
                kernel_size=self.config.proj_conv.kernel_size,
                stride=self.config.proj_conv.stride,
                bias=False
            ),
            nn.BatchNorm2d(self.config.out_channels),
            nn.ReLU()
        )

        self.after_block_activation = nn.ReLU()

        if "shortcut" in self.config:
            self.use_shortcut = True
            if self.config.shortcut.type == "id":
                self.shortcut = nn.Identity()
            elif self.config.shortcut.type == "avg":
                self.shortcut = nn.AvgPool2d(
                    kernel_size=self.config.shortcut.kernel_size,
                    stride=tuple(self.config.shortcut.stride),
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
        subsampling,
        encoder,
        head
    ):
        super().__init__()
        self.subsampling = load_class_by_config(subsampling)
        self.encoder = load_class_by_config(encoder)
        self.head = load_class_by_config(head)

        self.train_steps = []
        self.validation_steps = []

        self.apply(initialize_weights)

    def forward(self, log_mel_spec):
        # log_mel_spec: [batch_size, n_mels, T_in]
        log_mel_spec = log_mel_spec.unsqueeze(dim=1)  # [batch_size, 1, n_mels, T_in]
        x = self.subsampling(log_mel_spec)
        x = self.encoder(x)
        x = self.head(x)
        return x
