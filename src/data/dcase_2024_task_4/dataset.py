from torch.utils.data import Dataset
import os
import pandas as pd
import torch


class DCASE2024Task4Dataset(Dataset):
    
    def __init__(self, cfg):
        super().__init__()
        self.root = os.environ["SED_DATA_ROOT_DIR"]
        self.mel_specs_root = os.path.join(self.root, cfg.mel_specs.dir)
        self.mel_specs_df = pd.read_csv(os.path.join(self.root, cfg.mel_specs.meta), sep="\t")
    
    def __len__(self):
        return len(self.mel_specs_df)

    def __getitem__(self, idx):
        mel_spec_path = os.path.join(self.mel_specs_root, self.mel_specs_df.iloc[idx]["features_filename"])
        mel_spec = torch.load(mel_spec_path)
        return mel_spec
