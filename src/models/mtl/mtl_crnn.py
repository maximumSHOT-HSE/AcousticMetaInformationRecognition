import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
from src.utils import calculate_number_of_parameters
from src.utils import load_class_by_args
from omegaconf import OmegaConf


class MTL_CRNN(nn.Module):

    def __init__(
        self,
        common: dict,
        task_specific: list
    ):
        super().__init__()
        self.common = load_class_by_args(common)
        self.task_specific = nn.ModuleList([
            load_class_by_args(task_cfg) 
            for task_cfg in task_specific
        ])

    def forward(self, x: torch.tensor, task_id=None) -> torch.tensor:
        """
        x: tensor of shape [batch_size, C, T, F]
        """
        x = self.common(x)
        if task_id is not None:
            return self.task_specific[task_id](x)
        return [
            task_model(x)
            for task_model in self.task_specific
        ]

    def calculate_loss(self, task_id, *args, **kwargs):
        return self.task_specific[task_id].calculate_loss(*args, **kwargs)

    def validate(self, task_id, *args, **kwargs):
        return self.task_specific[task_id].validate(*args, **kwargs)

    def collect_validation_metrics(self, task_id, *args, **kwargs):
        return self.task_specific[task_id].collect_validation_metrics(*args, **kwargs)
