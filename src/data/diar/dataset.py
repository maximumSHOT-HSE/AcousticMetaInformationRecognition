from torch.utils.data import Dataset, RandomSampler, DistributedSampler
import pandas as pd
from omegaconf import OmegaConf
from tqdm import tqdm
tqdm.pandas()
from src.data.collators import COLLATE_TYPE
from hydra.utils import instantiate
import json
import torch
from time import time
from src.utils import measure_time


class DiarDataset(Dataset):
    
    def __init__(
        self,
        dataset_id,
        data_config_path,
        sampler=None,
        is_validation_set: bool = False
    ):
        super().__init__()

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
        
        self.debug_info()

    def debug_info(self):
        for part_name, part_df in self.part_name_to_df.items():
            total_duration = 0
            s1_duration = 0
            s2_duration = 0
            overlap = 0
            for row in part_df.iloc:
                total_duration += row["duration"]
                s1 = eval(row["s1_speech"])
                s2 = eval(row["s2_speech"])
                s1_duration += sum([r - l for l, r in s1])
                s2_duration += sum([r - l for l, r in s2])
                row_overlap = 0
                for l1, r1 in s1:
                    for l2, r2 in s2:
                        row_overlap += max(0, min(r1, r2) - max(l1, l2))
                
                overlap += row_overlap / row["duration"]
            
            overlap /= len(part_df)

            print(f"{part_name}: total_duration = {total_duration} | s1_dur = {s1_duration} | s2_dur = {s2_duration} | overlap = {overlap}")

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

        s1 = eval(row["s1_speech"])
        s2 = eval(row["s2_speech"])

        labels = torch.zeros((2, mel_spec.shape[1]), dtype=torch.long).to(device=mel_spec.device)  # [n_spk, T]
        for spk_id, segs in enumerate([s1, s2]):
            for l_sec, r_sec in segs:
                l = max(0, round(T * l_sec / row["duration"]))
                r = min(T - 1, round(T * r_sec / row["duration"]))

                if l <= r:
                    labels[spk_id, l: r + 1] = 1

        output = {
            "mel_spec": (mel_spec, COLLATE_TYPE.TORCH_PAD),                     # [n_mels, T]
            "labels": (labels, COLLATE_TYPE.TORCH_PAD),                         # [n_spk, T],
            "dataset_id": (self.dataset_id, COLLATE_TYPE.TORCH_NO_PAD),
            "filename": (wav_path, COLLATE_TYPE.LIST_NO_PAD),
            "duration": (row["duration"], COLLATE_TYPE.TORCH_NO_PAD),
            "part_name": (part_name, COLLATE_TYPE.LIST_NO_PAD),
        }

        return output
