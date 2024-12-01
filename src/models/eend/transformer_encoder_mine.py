import argparse
import json
import torch
import torch.nn as nn
import numpy as np


class MultiHeadSelfAttention(nn.Module):
    
    def __init__(
        self,
        n_units: int = 256,
        h: int = 4
    ):
        super().__init__()
        self.linear_q = nn.Linear(n_units, n_units)
        self.linear_k = nn.Linear(n_units, n_units)
        self.linear_v = nn.Linear(n_units, n_units)
        self.linear_out = nn.Linear(n_units, n_units)
        assert n_units % h == 0
        self.d_k = n_units // h
        self.h = h

    def forward(self, x: torch.tensor):
        # x: [batch_size, C, T, F]
        batch_size, C, T, F = x.shape
        x = x.permute(0, 2, 1, 3)  # [B, T, C, F]
        x = x.reshape(batch_size, T, C * F)  # [B, T, D]

        q = self.linear_q(x)  # [B, T, D=H*d]
        q = q.view(batch_size, T, self.h, self.d_k)  # [B, T, H, d]
        q = q.transpose(1, 2)  # [B, h, T, d]
        
        k = self.linear_k(x)  # [B, T, D=H*d]
        k = k.view(batch_size, T, self.h, self.d_k)  # [B, T, H, d]
        k = k.transpose(1, 2)  # [B, h, T, d]
        k = k.transpose(2, 3)  # [B, h, d, T]
        
        v = self.linear_v(x)  # [B, T, D=H*d]
        v = v.view(batch_size, T, self.h, self.d_k)  # [BC, T, H, d]
        v = v.transpose(1, 2)  # [B, h, T, d]
        
        scores = torch.matmul(q, k) / np.sqrt(self.d_k)  # [B, h, T, T]
        probs = torch.nn.functional.softmax(scores, dim=3)  # [B, h, T, T]
        
        x = torch.matmul(probs, v)          # [B, h, T, d]
        x = x.transpose(1, 2)               # [B, T, h, d]
        x = x.reshape(batch_size, T, -1)    # [B, T, D]
        x = self.linear_out(x)              # [B, T, D]
        x = x.reshape(batch_size, T, C, F)  # [B, T, C, F]
        x = x.transpose(1, 2)               # [B, C, T, F]

        return x


class TransformerEncoderLayer(nn.Module):
    
    def __init__(
        self,
        n_units: int = 256,
        h: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.lnorm = nn.LayerNorm(n_units)
        self.mhsa = MultiHeadSelfAttention(
            n_units=n_units,
            h=h
        )
        
    def forward(self, x):
        # x: [batch_size, C, T, F]
        print("-" * 50)
        print(x.shape)
        x = self.lnorm(x)
        print(x.shape)
        x = self.mhsa(x)
        print(x.shape)
        return x


class TransformerEncoder(nn.Module):

    def __init__(
        self,
        subsampling_layers: int = 3,
        input_dim: int = 128,
        input_channels: int = 1,
        n_layers: int = 4,
        n_units: int = 256,
        e_units: int = 256,
        h: int = 4,  # number of heads in MHSA
        dropout: float = 0.1
    ):
        super().__init__()
        self.subsampling = nn.Sequential(*[
            nn.Sequential(
                nn.Conv2d(
                    in_channels=input_channels,
                    out_channels=input_channels,
                    kernel_size=(3, 1),
                    stride=(2, 1),
                    padding=(1, 0)
                ),
                nn.BatchNorm2d(input_channels),
                nn.ReLU()
            )
            for _ in range(subsampling_layers)
        ])
        self.linear_in = nn.Linear(input_dim, n_units)
        self.lnorm_in = nn.LayerNorm(n_units)
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(
                n_units=n_units,
                h=h,
                dropout=dropout
            )
            for _ in range(n_layers)
        ])

    def forward(self, x: torch.tensor = None, *args, **kwargs):
        # x: [batch_size, C, T, F]
        print(x.shape)
        x = self.subsampling(x)
        print(x.shape)
        x = self.linear_in(x)
        print(x.shape)
        x = self.lnorm_in(x)
        print(x.shape)
        for l in self.layers:
            x = l(x)


def parse_args():
    parser = argparse.ArgumentParser()
    return parser.parse_args()


def main(args):
    encoder = TransformerEncoder()
    print(encoder)
    x = torch.randn(11, 1, 1000, 128)  # [B, C, T, F]
    encoder(x)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
