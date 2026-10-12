from torch.utils.data import Dataset, RandomSampler, DistributedSampler
import pandas as pd
from omegaconf import OmegaConf
from tqdm import tqdm
tqdm.pandas()
from src.data.collators import COLLATE_TYPE
from hydra.utils import instantiate
import json
import torch
import torch.nn.functional as FUNC
from time import time
from src.utils import measure_time
import numpy as np


class SedDataset(Dataset):

    def __init__(
        self,
        dataset_id,
        data_config_path,
        sampler=None,
        is_validation_set: bool = False,
        out_n_frames_scale: float = 4.005
    ):
        super().__init__()
        
        self.out_n_frames_scale = out_n_frames_scale
        
        self.dataset_id = dataset_id
        self.is_validation_set = is_validation_set
        
        cfg = OmegaConf.load(data_config_path)
        self.cfg = cfg
        self.part_name_to_df = {
            part_name: pd.read_csv(part.meta, sep="\t")
            for part_name, part in cfg.parts.items()
        }

        self.part_names = list(sorted(self.part_name_to_df.keys()))
        
        self.sampler = None
        if sampler is not None:
            sampler["_target_"] = sampler["name"]
            del sampler["name"]
            sampler["dataset"] = self
            self.sampler = instantiate(sampler)
            print(f"sampler = {self.sampler}")
        else:
            self.sampler = RandomSampler(self)

    def get_random_sampler(self):
        return self.sampler
    
    def get_parts_names(self):
        return self.part_names
    
    def get_part_id(self, idx):
        for part_name in self.part_names:
            part_len = len(self.part_name_to_df[part_name])
            if idx < part_len:
                return part_name, idx
            
            idx -= part_len
            
    def __len__(self):
        return sum([len(df) for part_name, df in self.part_name_to_df.items()])
    
    def __getitem__(self, idx):
        part_name, idx = self.get_part_id(idx)

        row = self.part_name_to_df[part_name].iloc[idx]

        wav_path = row["wav_path"]
        mel_spec = torch.load(row["features_path"])  # [n_mels, T]
        n_mels, T = mel_spec.shape

        out_frames = int(np.round(T / self.out_n_frames_scale))

        pseudo_labels = torch.tensor(torch.load(row["logits_path"])).to(mel_spec)  # [T2, n_labels]
        pseudo_labels = torch.transpose(pseudo_labels, 0, 1)  # [n_labels, T2]
        pseudo_labels = pseudo_labels.unsqueeze(dim=0)  # [1, n_labels, T2]
        pseudo_labels = FUNC.interpolate(pseudo_labels, out_frames)  # [1, n_labels, T]
        pseudo_labels = pseudo_labels.squeeze(dim=0)  # [n_labels, T]
        pseudo_labels = FUNC.sigmoid(pseudo_labels)  # [n_labels, T]

        output = {
            "mel_spec": (mel_spec, COLLATE_TYPE.TORCH_PAD),                      # [n_mels, T]
            "label": (pseudo_labels, COLLATE_TYPE.TORCH_PAD),                    # [n_labels, T],
            "dataset_id": (self.dataset_id, COLLATE_TYPE.TORCH_NO_PAD),
            "filename": (wav_path, COLLATE_TYPE.LIST_NO_PAD),
            "duration": (row["duration"], COLLATE_TYPE.LIST_NO_PAD),
            "part_name": (part_name, COLLATE_TYPE.LIST_NO_PAD),
            "out_frames": (out_frames, COLLATE_TYPE.TORCH_NO_PAD),
            "original_filename": ("Y" + row["original_filename"] + ".wav", COLLATE_TYPE.LIST_NO_PAD)
        }

        return output
