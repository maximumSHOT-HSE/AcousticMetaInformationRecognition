from omegaconf import OmegaConf
import json
import os
import random
import torch
import torch.nn as nn
from tqdm import tqdm
import torch.nn.functional as F
import math


class AfterCNN_RNNEmbedder(nn.Module):
    
    def __init__(
        self,
        input_size: int = 256,
        hidden_size: int = 256,
        num_layers: int = 2,
        emb_size: int = 768,
        loss_weight: float = 1.0,
    ):
        super().__init__()
        self.rnn = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )
        self.out_proj = nn.Linear(2 * hidden_size, emb_size)
        self.loss_weight = loss_weight

    def forward(self, x: torch.tensor):
        # x: [batch_size, T, F]
        x = self.rnn(x)[0]  # [batch_size, T, F]
        x = self.out_proj(x)
        return x

    def calculate_loss(self, embedder_output, target_embeddings):
        # embedder_output: [batch_size, T, F]
        # target_embeddings: [batch_size, F, T]
        T = embedder_output.shape[1]
        target_embeddings = F.interpolate(target_embeddings, size=T)  # [batch_size, F, T]
        target_embeddings = target_embeddings.transpose(1, 2)  # [batch_size, T, F]
        return F.mse_loss(input=embedder_output, target=target_embeddings)
