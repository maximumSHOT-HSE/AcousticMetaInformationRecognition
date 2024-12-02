import argparse
import json
import torch
import torch.nn as nn
import numpy as np


class MultiHeadSelfAttention(nn.Module):
    
    def __init__(
        self,
        hidden_dim: int = 256,
        h: int = 4
    ):
        super().__init__()
        self.linear_q = nn.Linear(hidden_dim, hidden_dim)
        self.linear_k = nn.Linear(hidden_dim, hidden_dim)
        self.linear_v = nn.Linear(hidden_dim, hidden_dim)
        self.linear_out = nn.Linear(hidden_dim, hidden_dim)
        assert hidden_dim % h == 0
        self.d_k = hidden_dim // h
        self.h = h

    def forward(self, x: torch.tensor):
        # x: [B, T, D]
        batch_size, T, D = x.shape

        q = self.linear_q(x)  # [B, T, D=h*d]
        q = q.view(batch_size, T, self.h, self.d_k)  # [B, T, h, d]
        q = q.transpose(1, 2)  # [B, h, T, d]
        
        k = self.linear_k(x)  # [B, T, D=h*d]
        k = k.view(batch_size, T, self.h, self.d_k)  # [B, T, h, d]
        k = k.transpose(1, 2)  # [B, h, T, d]
        k = k.transpose(2, 3)  # [B, h, d, T]
        
        v = self.linear_v(x)  # [B, T, D=h*d]
        v = v.view(batch_size, T, self.h, self.d_k)  # [B, T, h, d]
        v = v.transpose(1, 2)  # [B, h, T, d]

        scores = torch.matmul(q, k) / np.sqrt(self.d_k)  # [B, h, T, T]
        probs = torch.nn.functional.softmax(scores, dim=3)  # [B, h, T, T]
        
        x = torch.matmul(probs, v)          # [B, h, T, d]
        x = x.transpose(1, 2)               # [B, T, h, d]
        x = x.reshape(batch_size, T, -1)    # [B, T, D]
        x = self.linear_out(x)              # [B, T, D]

        return x


class TransformerEncoderLayer(nn.Module):
    
    def __init__(
        self,
        hidden_dim: int = 256,
        h: int = 4
    ):
        super().__init__()
        self.lnorm1 = nn.LayerNorm(hidden_dim)
        self.mhsa = MultiHeadSelfAttention(
            hidden_dim=hidden_dim,
            h=h
        )
        self.lnorm2 = nn.LayerNorm(hidden_dim)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x):
        # x: [batch_size, T, F]
        x = self.lnorm1(x)
        x = x + self.mhsa(x)
        x = self.lnorm2(x)
        x = x + self.ff(x)
        return x


class TransformerEncoder(nn.Module):

    def __init__(
        self,
        subsampling_layers: int = 3,
        input_dim: int = 128,
        n_layers: int = 4,
        hidden_dim: int = 256,
        h: int = 4,  # number of heads in MHSA
    ):
        super().__init__()
        self.subsampling = nn.Sequential(*[
            nn.Sequential(
                nn.Conv1d(
                    in_channels=input_dim,
                    out_channels=input_dim,
                    kernel_size=3,
                    stride=2,
                    padding=1
                ),
                nn.BatchNorm1d(input_dim),
                nn.ReLU()
            )
            for _ in range(subsampling_layers)
        ])
        self.linear_in = nn.Linear(input_dim, hidden_dim)
        self.lnorm_in = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(
                hidden_dim=hidden_dim,
                h=h
            )
            for _ in range(n_layers)
        ])
        self.lnorm_out = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.tensor = None, *args, **kwargs):
        # x: [batch_size, T, F]
        x = x.transpose(1, 2)  # [B, F, T]
        x = self.subsampling(x)
        x = x.transpose(1, 2)  # [B, T, F]
        
        x = self.linear_in(x)
        x = self.lnorm_in(x)
        
        for l in self.layers:
            x = l(x)
        
        x = self.lnorm_out(x)
        
        return x  # [B, T, F]


def parse_args():
    parser = argparse.ArgumentParser()
    return parser.parse_args()


def main(args):
    encoder = TransformerEncoder()
    print(encoder)
    x = torch.randn(11, 1000, 128)  # [B, C, T, F]
    encoder(x)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
