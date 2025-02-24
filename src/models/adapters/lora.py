import torch
import torch.nn as nn


class LoRaConv2dAvgPool(nn.Module):

    def __init__(
        self,
        input_size: int = 128,
        hidden_size: int = 32,
        output_size: int = 64,
        pooling: list = [2, 2]
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(input_size, hidden_size, kernel_size=1),
            nn.ReLU(),
            nn.AvgPool2d((pooling[0], pooling[1])),
            nn.Conv2d(hidden_size, output_size, kernel_size=1),
        )

    def forward(self, x):
        # [B, C, T, F]
        return self.net(x)


class LoRaLinear(nn.Module):

    def __init__(
        self,
        input_size: int = 128,
        hidden_size: int = 32,
        output_size: int = 64,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        return self.net(x)
