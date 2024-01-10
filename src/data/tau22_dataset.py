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
        df = df[df.apply(
            lambda x: (x["fold_id"] in self.config.folds) ^ (not self.config.get("use_folds", True)),
            axis=1
        )]

        print(f"folds = {set(df['fold_id'].values)}")

        le = preprocessing.LabelEncoder()        

        label_id_to_index = {l: i for i, l in enumerate(config.label_ids)}
        print(f"label_id_to_index = {label_id_to_index}", flush=True)
        
        df = df[df.apply(lambda x: x["scene_label"] in label_id_to_index, axis=1)]
        print(df, flush=True)
        print(set(df["scene_label"].tolist()))

        self.labels = torch.tensor(
            [label_id_to_index[x] for x in df[["scene_label"]].values.reshape(-1)],
            dtype=int
        )
        self.devices = le.fit_transform(df[["source_label"]].values.reshape(-1))
        self.cities = le.fit_transform(df["identifier"].apply(lambda loc: loc.split("-")[0]).values.reshape(-1))
        self.files = df[["filename"]].values.reshape(-1)
        self.sig_files = df[["signal_filename"]].values.reshape(-1)
        self.dataset_dir = self.config.dataset_dir
        self.sr = self.config.sr
        
        self.sig_cache = [None for _ in self.sig_files]

    def __getitem__(self, index):
        if self.sig_cache[index] is None:
            self.sig_cache[index] = np.load(os.path.join(self.config.dataset_dir, self.sig_files[index]))
        return self.sig_cache[index], self.files[index], self.labels[index], self.devices[index], self.cities[index]

    def __len__(self):
        return len(self.files)
