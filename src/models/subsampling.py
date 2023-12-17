import torch.nn as nn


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
