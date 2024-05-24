from src.models.mel import AugmentMelSTFT
import torch.nn as nn
from src.utils import load_class_by_config
import torch
import torch.nn.functional as F
from src.utils import calculate_number_of_parameters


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

    def describe_size(self, name: str = "", tab: str = "", total_params: int = None):
        n_params = calculate_number_of_parameters(self)
        if total_params is None:
            total_params = n_params        
        print(f"{tab}{name} params : {n_params} | {round(100 * n_params / total_params, 2)}%")
        print(f"{tab}  {name}.block params : {calculate_number_of_parameters(self.block)} | "
              f"{round(100 * calculate_number_of_parameters(self.block) / total_params, 2)}%")
        if self.use_shortcut:
            print(f"{tab}  {name}.shortcut params : {calculate_number_of_parameters(self.shortcut)} | "
                  f"{round(100 * calculate_number_of_parameters(self.shortcut) / total_params, 2)}%")
        print(f"{tab}  {name}.after_block_norm params : {calculate_number_of_parameters(self.after_block_norm)} | "
              f"{round(100 * calculate_number_of_parameters(self.after_block_norm) / total_params, 2)}%")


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

    def describe_size(self, name: str = "", tab: str = "", total_params: int = None):
        n_params = calculate_number_of_parameters(self)
        if total_params is None:
            total_params = n_params
        print(f"{tab}{name} params : {round(100 * n_params / total_params, 2)}%")
        for i, b in enumerate(self.blocks):
            b.describe_size(name + f".block[{i}]", tab + "  ", total_params)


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

    def describe_size(self, name: str = "cp_mobile", tab: str = "", total_params: int = None):
        n_params = calculate_number_of_parameters(self)
        if total_params is None:
            total_params = n_params
        print(f"{tab}{name} params : {n_params} | {round(100 * n_params / total_params, 2)}%")
        self.subsampling.describe_size(name + ".subsampling", tab + "  ", total_params)
        self.encoder.describe_size(name + ".encoder", tab + "  ", total_params)
        self.head.describe_size(name + ".head", tab + "  ", total_params)
