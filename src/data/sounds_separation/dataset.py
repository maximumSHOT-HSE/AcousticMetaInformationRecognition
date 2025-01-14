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
from src.utils import load_class_by_config


class SoundsSeparationPartDataset(Dataset):
    
    def __init__(
        self, 
        cfg,
        features_extractor,
        part_id: int = None,
        is_validation_set: bool = False,
        sr: int = 16_000
    ):
        super().__init__()

        self.root = os.environ["SED_DATA_ROOT_DIR"]
        self.df = pd.read_csv(os.path.join(self.root, cfg.meta), sep="\t").drop_duplicates().sort_values(by=["mix_filename"])
        self.mix_audio_root = os.path.join(self.root, cfg.wavs)

        self.features_extractor = features_extractor
        self.part_id = part_id
        self.is_validation_set = is_validation_set
        self.sr = sr

    def __len__(self):
        return len(self.df)

    def load_audio(self, filename: str) -> torch.tensor:
        x, sr = torchaudio.load(filename)
        x = torchaudio.functional.resample(x, orig_freq=sr, new_freq=self.sr)
        return x[0]  # [T]

    def __getitem__(self, idx):
        mix_full_path = os.path.join(self.mix_audio_root, os.path.basename(self.df.iloc[idx]["mix_filename"]))

        mix_features = self.load_audio(mix_full_path)  # [T]
        mix_features = mix_features.unsqueeze(dim=0)   # [1, T] for collating

        single_audio_paths = eval(self.df.iloc[idx]["filenames_to_mix"])
        if eval(self.df.iloc[idx]["events_types_per_sample"])[-1] == "noise":
            single_audio_paths.pop()

        single_features = [self.load_audio(p) for p in single_audio_paths]  # [num_spk, T]
        max_T = mix_features.shape[1]
        if not all(len(wav) <= max_T for wav in single_features):
            print("=" * 100)
            print(f"ERROR")
            print(f"idx: {idx}")
            print(self.df.iloc[idx])
            for c in self.df.columns:
                print("\t", c, "\t", self.df.iloc[idx][c])
            print("=" * 100, flush=True)
        single_features = torch.stack([torch.cat((wav, torch.zeros(max_T - len(wav)).to(wav))) for wav in single_features])
        num_spk = torch.tensor([single_features.shape[0]], dtype=torch.long)
        single_features = single_features.transpose(0, 1).reshape(1, -1)  # [1, sum_of_T] concat by time frames: first time frame for each of the speakers, then seconds time frame, etc. For correct padding

        output = {
            "mix": (mix_features, COLLATE_TYPE.TORCH_PAD),
            "single": (single_features, COLLATE_TYPE.TORCH_PAD),
            "num_spk": (num_spk, COLLATE_TYPE.TORCH_NO_PAD),
            "part_id": (torch.tensor([self.part_id], dtype=torch.long), COLLATE_TYPE.TORCH_NO_PAD)
        }

        return output


class SoundsSeparationDataset(Dataset):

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
                SoundsSeparationPartDataset(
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
        item["dataset_id"] = (torch.tensor([self.dataset_id], dtype=torch.long), COLLATE_TYPE.TORCH_NO_PAD)
        return item


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser.parse_args()


def main(args):
    cfg = OmegaConf.load(args.config)
    cfg["model"]["exp_dir"] = os.path.abspath(os.path.dirname(args.config))
    model = load_class_by_config(cfg.model)
    # ds = model.train_dl.dataset.datasets[0]
    # print(ds[0])
    for batch in model.train_dl:
        print("=" * 100)
        for k, v in batch.items():
            print(k, v)
        for s in batch["single"]:
            print("\t", s[0, -160_000:].max())
        break


if __name__ == "__main__":
    args = parse_args()
    main(args)
