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
        features_encoder
    ):
        super().__init__()
        self.features_encoder = load_class_by_args(features_encoder)

    def forward(self, x: torch.tensor = None, tcn_bottleneck_features: torch.tensor = None, *args, **kwargs) -> torch.tensor:
        """
        x: tensor of shape [batch_size, C, T, F]. Usually, it is log-mel-spec
        tcn_bottleneck_features: [batch_size, 1, T, F]
        """
        assert x.shape[1] == 1
        x = x.squeeze(dim=1)
        ex = self.features_encoder(x)
        print(x.shape, ex.shape)
