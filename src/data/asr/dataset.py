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
from src.utils import load_class_by_args, load_state_dict
import sentencepiece as spm


class ASRPartDataset(Dataset):
    
    def __init__(
        self, 
        cfg,
        tokenizer_model_path: str,
        features_extractor,
        part_id: int = None,
        is_validation_set: bool = False,
        sr: int = 16_000
    ):
        super().__init__()

        self.root = os.environ["ASR_DATA_ROOT_DIR"]
        self.mel_specs_dir = os.path.join(self.root, cfg["mel_specs_dir"])
        self.df = pd.read_csv(os.path.join(self.root, cfg["meta"]), sep="\t")
        
        self.tokenizer_model_path = os.path.join(self.root, tokenizer_model_path)
        self.tokenizer = spm.SentencePieceProcessor(model_file=self.tokenizer_model_path)
        
        self.features_extractor = features_extractor
        self.part_id = part_id
        self.is_validation_set = is_validation_set
        self.sr = sr

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        mel_spec_abs_path = os.path.join(self.mel_specs_dir, self.df.iloc[idx]["features_filename"])
        mel_spec = torch.load(mel_spec_abs_path)  # [n_mels, T]
        
        if not self.is_validation_set:
            mel_spec = self.features_extractor.apply_aug(mel_spec)  # [n_mels, T]
        
        text = self.df.iloc[0]["text"]        
        tokens = torch.tensor(self.tokenizer.encode(text)).unsqueeze(dim=0)  # [1, T]

        return {
            "tokens": (tokens, COLLATE_TYPE.TORCH_PAD),                                        # [U]
            "mel_spec": (mel_spec, COLLATE_TYPE.TORCH_PAD),                                   # [n_mels, T]
            "tokens_length": (torch.tensor(tokens.shape[-1]), COLLATE_TYPE.TORCH_NO_PAD),          # [1]
            "mel_spec_length": (torch.tensor(mel_spec.shape[1]), COLLATE_TYPE.TORCH_NO_PAD),  # [1]
            "part_id": (self.part_id, COLLATE_TYPE.LIST_NO_PAD),               # [1]
            "mel_spec_abs_path": (mel_spec_abs_path, COLLATE_TYPE.LIST_NO_PAD),
            "text": (text, COLLATE_TYPE.LIST_NO_PAD),
        }


class ASRDataset(Dataset):

    def __init__(
        self,
        tokenizer_model_path,
        features_extractor,
        dataset_id,
        data_config_path,
        batch_parts,
        is_validation_set: bool = False,
        sr: int = 16_000
    ):
        super().__init__()
        self.tokenizer_model_path = tokenizer_model_path
        self.features_extractor = features_extractor
        self.dataset_id = dataset_id
        self.batch_parts = batch_parts
        self.is_validation_set = is_validation_set
        self.sr = sr

        if data_config_path is not None:
            self.data_cfg = OmegaConf.load(data_config_path)

            self.parts_datasets_list = [
                ASRPartDataset(
                    cfg=self.data_cfg.parts[batch_part.name],
                    tokenizer_model_path=tokenizer_model_path,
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
        item["dataset_id"] = (torch.tensor(self.dataset_id), COLLATE_TYPE.TORCH_NO_PAD)
        return item


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser.parse_args()


def main(args):
    cfg = OmegaConf.load(args.config)
    ds = load_class_by_args(
        cfg.model.val_ds.datasets[0],
        add_args={
            "features_extractor": None,
            "dataset_id": 0
        }
    )
    print(ds)
    print(ds[0])


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
