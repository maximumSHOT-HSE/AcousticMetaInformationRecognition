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
from torch.utils.data import RandomSampler
from tqdm import tqdm
tqdm.pandas()
from src.data.collators import COLLATE_TYPE


class DCASE2024Task1Dataset(Dataset):
    
    def __init__(
        self,
        features_extractor,
        dataset_id,
        data_config_path,
        is_validation_set: bool = False,
        white_noise: dict = None
    ):
        super().__init__()
        self.root = os.environ["ASC_DATA_ROOT_DIR"]
        cfg = OmegaConf.load(data_config_path)
        self.cfg = cfg
        self.features_extractor = features_extractor
        self.dataset_id = dataset_id
        self.parts = []
        for part in cfg.parts:
            meta_info_tsv_path = os.path.join(self.root, part.meta)
            df = pd.read_csv(meta_info_tsv_path, sep="\t")
            audio_root = os.path.join(self.root, part.audio_dir)
            mel_specs_root = os.path.join(self.root, part.mel_specs_dir)
            if os.environ.get("DEBUG", False):
                df["duration"] = 1
            else:
                df = df[
                    df.parallel_apply(
                        lambda x: os.path.exists(os.path.join(audio_root, x["filename"])),
                        axis=1
                    )
                ].reset_index(drop=True)
                df["duration"] = df.parallel_apply(lambda x: librosa.get_duration(path=os.path.join(audio_root, x["filename"])), axis=1)

            self.parts.append({
                "meta_info_tsv_path": meta_info_tsv_path,
                "df": df,
                "audio_root": audio_root,
                "mel_specs_root": mel_specs_root
            })
        
        self.label_name_to_id = {lbl: i for i, lbl in enumerate(self.cfg.label_ids)}
        self.is_validation_set = is_validation_set
        self.white_noise = white_noise

    def get_labels(self):
        return self.cfg.label_ids

    def get_random_sampler(self):
        return RandomSampler(self)
    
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
        audio_path = os.path.join(self.parts[part_id]["audio_root"], row["filename"])
        mel_spec_path = os.path.join(self.parts[part_id]["mel_specs_root"], row["features_filename"])
        mel_spec = torch.load(mel_spec_path)  # [n_mels, T]
        
        if not self.is_validation_set:
            mel_spec = self.features_extractor.apply_aug(mel_spec)

            if self.white_noise is not None:
                mel_spec = self.features_extractor.add_white_noise(mel_spec, **self.white_noise)

        label = torch.tensor([self.label_name_to_id.get(row["scene_label"] if "scene_label" in row else "", -1)]) \
            .to(mel_spec.device).long()

        output = {
            "mel_spec": (mel_spec, COLLATE_TYPE.TORCH_PAD),                      # [n_mels, T]
            "label": (label, COLLATE_TYPE.TORCH_NO_PAD),                         # [1],
            "dataset_id": (self.dataset_id, COLLATE_TYPE.TORCH_NO_PAD),
            "filename": (os.path.abspath(audio_path), COLLATE_TYPE.LIST_NO_PAD)
        }

        return output
