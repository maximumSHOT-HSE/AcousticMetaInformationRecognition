import torch.nn as nn
import torch
from src.utils import calculate_number_of_parameters


class ConvAvgPoolClassificationHead(nn.Module):
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.head = nn.Sequential(
            nn.Conv2d(
                in_channels=self.config.in_channels,
                out_channels=self.config.n_classes,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False
            ),
            nn.BatchNorm2d(self.config.n_classes),
            nn.AdaptiveAvgPool2d(output_size=(1, 1))
        )
    
    def forward(self, x):
        # x: [batch_size, C, H, W]
        x = self.head(x)  # [batch_size, C, 1, 1]
        x = x.squeeze(dim=2)  # [batch_size, C, 1]
        x = x.squeeze(dim=2)  # [batch_size, C]
        return x

    def describe_size(self, name: str = "", tab: str = "", total_params: int = None):
        n_params = calculate_number_of_parameters(self)
        if total_params is None:
            total_params = n_params
        print(f"{tab}{name} params : {calculate_number_of_parameters(self)} | "
              f"{round(100 * n_params / total_params, 2)}%")
