from torch.utils.data import Dataset as TorchDataset
import librosa
import pandas as pd
import torch
from sklearn import preprocessing
import numpy as np
import os


class BasicDCASE22Dataset(TorchDataset):

    # def __init__(self, df: pd.DataFrame, dataset_dir, sr=32000, resampled_wavs_cache_dir_path=None):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        df = pd.read_csv(self.config.meta_tsv_path, sep="\t")
        df = df[df.apply(lambda x: x["fold_id"] in self.config.folds, axis=1)]
        
        le = preprocessing.LabelEncoder()        
        self.labels = torch.from_numpy(le.fit_transform(df[["scene_label"]].values.reshape(-1)))
        self.devices = le.fit_transform(df[["source_label"]].values.reshape(-1))
        self.cities = le.fit_transform(df["identifier"].apply(lambda loc: loc.split("-")[0]).values.reshape(-1))
        self.files = df[["filename"]].values.reshape(-1)
        self.dataset_dir = self.config.dataset_dir
        self.sr = self.config.sr
        if self.config.resampled_wavs_cache_dir_path is not None:
            self.cache_dir_path = os.path.join(self.config.resampled_wavs_cache_dir_path, f"tau22_r{self.sr}")
            os.makedirs(self.cache_dir_path, exist_ok=True)
        else:
            self.cache_dir_path = None

    def __getitem__(self, index):
        if self.cache_dir_path:
            cpath = os.path.join(self.cache_path, str(index) + ".pt")
            try:
                sig = torch.load(cpath)
            except FileNotFoundError:
                sig, _ = librosa.load(os.path.join(self.dataset_dir, self.files[index]), sr=self.sr, mono=True)
                sig = torch.from_numpy(sig[np.newaxis])
                torch.save(sig, cpath)
        else:
            sig, _ = librosa.load(os.path.join(self.dataset_dir, self.files[index]), sr=self.sr, mono=True)
            sig = torch.from_numpy(sig[np.newaxis])
        return sig.reshape(-1), self.files[index], self.labels[index], self.devices[index], self.cities[index]

    def __len__(self):
        return len(self.files)
