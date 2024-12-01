from torch.utils.data import Dataset
import os
import pandas as pd
import torch
import librosa
from typing import Dict
import numpy as np
from collections import defaultdict
from pandarallel import pandarallel
pandarallel.initialize(progress_bar=True, nb_workers=8)
from omegaconf import OmegaConf
from torch.utils.data import WeightedRandomSampler
import torch.nn.functional as F
import torchaudio
from src.data.collators import COLLATE_TYPE
import argparse
import json


class SpeakerDiarizationPartDataset(Dataset):
    
    def __init__(
        self, 
        cfg,
        features_extractor,
        part_id: int = None,
        is_validation_set: bool = False,
        sr: int = 16_000
    ):
        super().__init__()

        self.root = os.environ["SS_DATA_ROOT_DIR"]

        self.mix_audio_root = os.path.join(self.root, cfg["mix"])
        self.single_audio_roots = [os.path.join(self.root, r) for r in cfg["single"]]

        self.mix_filenames = set(os.listdir(self.mix_audio_root))
        self.single_filenames = [set(os.listdir(r)) for r in self.single_audio_roots]
        
        self.filenames = list(sorted(set.intersection(*([self.mix_filenames] + self.single_filenames))))
        print(f"Found {len(self.filenames)} filenames")

        self.features_extractor = features_extractor
        self.part_id = part_id
        self.is_validation_set = is_validation_set
        self.sr = sr

    def __len__(self):
        return len(self.filenames)

    def load_audio(self, filename: str) -> torch.tensor:
        x, sr = torchaudio.load(filename)
        x = torchaudio.functional.resample(x, orig_freq=sr, new_freq=self.sr)
        return x[0]  # [T]

    def __getitem__(self, idx):
        mix_full_path = os.path.join(self.mix_audio_root, self.filenames[idx])
        single_audio_paths = [os.path.join(r, self.filenames[idx]) for r in self.single_audio_roots]

        mix_features = self.load_audio(mix_full_path)  # [T]
        mix_features = mix_features.unsqueeze(dim=0)   # [1, T] for collating
        single_features = torch.stack([self.load_audio(p) for p in single_audio_paths])  # [n_spk, T]

        output = {
            "mix": (mix_features, COLLATE_TYPE.TORCH_PAD),
            "single": (single_features, COLLATE_TYPE.TORCH_PAD),
            "part_id": (self.part_id, COLLATE_TYPE.TORCH_NO_PAD)
        }

        return output


class SpeakerDiarizationDataset(Dataset):

    def __init__(
        self,
        features_extractor,
        dataset_id,
        data_config_path,
        batch_parts,
        is_validation_set: bool = False,
        sr: int = 16_000
    ):
        super().__init__()
        self.features_extractor = features_extractor
        self.dataset_id = dataset_id
        self.batch_parts = batch_parts
        self.is_validation_set = is_validation_set
        self.sr = sr

        if data_config_path is not None:
            self.data_cfg = OmegaConf.load(data_config_path)

            self.parts_datasets_list = [
                SpeakerDiarizationPartDataset(
                    cfg=self.data_cfg.parts[batch_part.name],
                    features_extractor=self.features_extractor,
                    part_id=i,
                    is_validation_set=self.is_validation_set,
                    sr=self.sr
                )
                for i, batch_part in enumerate(self.batch_parts)
            ]
        else:
            self.data_cfg = None
            self.parts_datasets_list = []

    def get_parts_datasets_list(self):
        return self.parts_datasets_list
    
    def get_parts_names(self):
        return [batch_part.name for batch_part in self.batch_parts]

    def get_random_sampler(self):
        weights = []
        for batch_part, ds in zip(self.batch_parts, self.parts_datasets_list):
            weights += [batch_part.batch_ratio / len(ds)] * len(ds)
        return WeightedRandomSampler(
            weights=weights,
            num_samples=len(self)
        )
    
    def __len__(self):
        return sum(len(ds) for ds in self.parts_datasets_list)        

    def get_part_id(self, idx):
        for i, ds in enumerate(self.parts_datasets_list):
            if idx < len(ds):
                return i, idx
            idx -= len(ds)

    def __getitem__(self, idx):
        part_id, idx = self.get_part_id(idx)
        item = self.parts_datasets_list[part_id][idx]
        item["dataset_id"] = (self.dataset_id, COLLATE_TYPE.TORCH_NO_PAD)
        return item


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser.parse_args()


def main(args):
    cfg = OmegaConf.load(args.config)
    print(cfg)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
