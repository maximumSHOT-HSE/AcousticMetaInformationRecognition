import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
from src.utils import calculate_number_of_parameters
from src.models.cnn import CNN
import tempfile
import os
from scipy.ndimage import median_filter
import numpy as np
import sed_scores_eval
from sed_scores_eval import collar_based, intersection_based
from src.data.augs import mixup
import json
from omegaconf import OmegaConf
from src.utils import load_class_by_args, load_class_by_config
import argparse


class EEND_EDA(nn.Module):

    def __init__(
        self,
        features_encoder,
        input_merge_type: str,
        lstm_encoder,
        lstm_decoder
    ):
        super().__init__()
        self.features_encoder = load_class_by_args(features_encoder)
        self.input_merge_type = input_merge_type
        self.lstm_encoder = load_class_by_args(lstm_encoder)
        self.lstm_decoder = load_class_by_args(lstm_decoder)
        self.attr_linear = nn.Sequential(
            nn.Linear(lstm_decoder.hidden_size, 1),
            nn.Sigmoid()
        )

    def merge_input(self, x: torch.tensor, tcn_bottleneck_features: torch.tensor):
        # x: [B, T, F]
        # tcn_bottleneck_features: [B, T, F']
        if self.input_merge_type == 'cat':
            return torch.cat((x, tcn_bottleneck_features), dim=2)  # [B, T, F + F']
        elif self.input_merge_type == 'mel':
            return x
        elif self.input_merge_type == 'tcn':
            return tcn_bottleneck_features
        else:
            raise ValueError(f"Unrecognized input merge type = {self.input_merge_type}")

    def forward(
        self,
        x: torch.tensor = None,
        tcn_bottleneck_features: torch.tensor = None,
        num_spk: int = None,
        *args, **kwargs
    ) -> torch.tensor:
        """
        x: tensor of shape [batch_size, T, F]. Usually, it is log-mel-spec
        tcn_bottleneck_features: [batch_size, T, F']
        """
        input = self.merge_input(x, tcn_bottleneck_features)  # [B, T, F]
        
        E = self.features_encoder(input)  # [B, T, F]
        batch_size, _, F = E.shape
                
        _, (h_n, c_n) = self.lstm_encoder(E)

        assert num_spk is not None
        attr, _ = self.lstm_decoder(
            torch.zeros(batch_size, num_spk + 1, F).to(E),
            (h_n, c_n)
        )  # [B, num_spk + 1, F]
        
        attr_exist_prob = self.attr_linear(attr)  # [B, num_spk + 1, 1]
        attr_exist_prob = attr_exist_prob.squeeze(dim=2)  # [B, num_spk + 1]

        A = attr.transpose(1, 2)[:, :, :-1]  # [B, F, num_spk]
        diarization_matrix = torch.matmul(E, A)  # [B, T, num_spk]
        diarization_matrix = torch.nn.functional.sigmoid(diarization_matrix)        
        diarization_matrix = diarization_matrix.transpose(1, 2)  # [B, num_spk, T]

        return diarization_matrix, attr_exist_prob
