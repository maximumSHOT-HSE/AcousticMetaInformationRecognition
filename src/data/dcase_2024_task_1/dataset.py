from torch.utils.data import Dataset
import os
import pandas as pd
import torch
import librosa
from typing import Dict
import numpy as np
from collections import defaultdict


class DCASE2024Task1Dataset(Dataset):
    
    def __init__(self, cfg):
        super().__init__()
        self.root = os.environ["ASC_DATA_ROOT_DIR"]
        self.cfg = cfg
        self.parts = []
        for part in cfg.parts:
            meta_info_tsv_path = os.path.join(self.root, part.meta)
            df = pd.read_csv(meta_info_tsv_path, sep="\t").sort_values(by=["duration"])
            mel_specs_root = os.path.join(self.root, part.mel_specs_dir)
            self.parts.append({
                "meta_info_tsv_path": meta_info_tsv_path,
                "df": df,
                "mel_specs_root": mel_specs_root
            })
        self.label_name_to_id = {lbl: i for i, lbl in enumerate(self.cfg.label_ids)}

    def get_part_id(self, idx):
        for i, part in enumerate(self.parts):
            if idx < len(part["df"]):
                return i, idx
            idx -= len(part["df"])

    def get_meta_info(self, idx):
        part_id, idx = self.get_part_id(idx)
        return self.parts[part_id]["df"].iloc[idx]

    def __len__(self):
        return sum(len(part["df"]) for part in self.parts)

    def __getitem__(self, idx):
        part_id, idx = self.get_part_id(idx)
        
        row = self.parts[part_id]["df"].iloc[idx]
        mel_spec_path = os.path.join(self.parts[part_id]["mel_specs_root"], row["features_filename"])
        mel_spec = torch.load(mel_spec_path)  # [n_mels, T]

        label = torch.tensor([self.label_name_to_id[row["scene_label"]]]) \
            .to(mel_spec.device).long()

        output = {
            "mel_spec": mel_spec,          # [n_mels, T]
            "label": label                 # [1]
        }

        return output
