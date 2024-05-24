import torch.nn as nn
from src.utils import calculate_number_of_parameters


class Subsampling(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.conv1 = nn.Sequential(
            nn.Conv2d(
                in_channels=self.config.in_channels,
                out_channels=self.config.base_channels // 4,
                kernel_size=self.config.kernel_size,
                stride=self.config.stride
            ),
            nn.BatchNorm2d(self.config.base_channels // 4),
            nn.ReLU()
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(
                in_channels=self.config.base_channels // 4,
                out_channels=self.config.base_channels,
                kernel_size=self.config.kernel_size,
                stride=self.config.stride,
                padding=1
            ),
            nn.BatchNorm2d(self.config.base_channels),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x

    def describe_size(self, name: str = "", tab: str = "", total_params: int = None):
        n_params = calculate_number_of_parameters(self)
        if total_params is None:
            total_params = n_params
        print(f"{tab}{name} params: {n_params} | {round(100 * n_params / total_params, 2)}%")
        print(f"{tab}  {name}.conv1 params: {calculate_number_of_parameters(self.conv1)} | "
              f"{round(100 * calculate_number_of_parameters(self.conv1) / total_params, 2)}%")
        print(f"{tab}  {name}.conv2 params: {calculate_number_of_parameters(self.conv2)} | "
              f"{round(100 * calculate_number_of_parameters(self.conv2) / total_params, 2)}%")
