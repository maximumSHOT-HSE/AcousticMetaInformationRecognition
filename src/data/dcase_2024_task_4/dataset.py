from torch.utils.data import Dataset
import os
import pandas as pd
import torch
import librosa
from typing import Dict
import numpy as np
from collections import defaultdict


class DCASE2024Task4Dataset(Dataset):
    
    def __init__(
        self, 
        cfg, 
        label_name_to_id: Dict[str, int],
        out_n_frames_scale: int,
        id: int = None
    ):
        super().__init__()
        self.type = cfg.type
        self.root = os.environ["SED_DATA_ROOT_DIR"]
        self.mel_specs_root = os.path.join(self.root, cfg.mel_specs.dir)
        self.meta_info_tsv_path = os.path.join(self.root, cfg.mel_specs.meta)
        self.df = pd.read_csv(self.meta_info_tsv_path, sep="\t").sort_values(by=["duration"])
        self.embeddings_root = None
        if "embeddings" in cfg:
            self.meta_info_tsv_path = os.path.join(self.root, cfg.embeddings.meta)
            embeddings_df = pd.read_csv(self.meta_info_tsv_path, sep="\t").sort_values(by=["duration"])
            
            mel_specs_df_columns = set(self.df.columns)
            embeddings_df_columns = set(embeddings_df.columns)
            
            assert mel_specs_df_columns == (mel_specs_df_columns & embeddings_df_columns)
            self.df = embeddings_df
            self.embeddings_root = os.path.join(self.root, cfg.embeddings.dir)

        self.label_name_to_id = label_name_to_id
        self.n_labels = max(self.label_name_to_id.values()) + 1  # some of the keys may be mapped into the same class
        self.labels = [None for _ in range(self.n_labels)]
        for label_name, label_id in label_name_to_id.items():
            self.labels[label_id] = label_name

        self.out_n_frames_scale = out_n_frames_scale

        self.filenames = list(sorted(set(self.df["filename"])))
        self.filename_to_rows = defaultdict(list)

        for row in self.df.iloc:
            self.filename_to_rows[row["filename"]].append(row)
            
        self.id = id

    def get_meta_info(self, idx):
        filename = self.filenames[idx]
        return self.filename_to_rows[filename]

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]

        any_row = self.filename_to_rows[filename][0]
        mel_spec_path = os.path.join(self.mel_specs_root, any_row["features_filename"])
        mel_spec = torch.load(mel_spec_path)  # [n_mels, T]
        mel_spec_len = mel_spec.shape[1]

        out_frames = int(np.ceil(mel_spec.shape[1] / self.out_n_frames_scale))

        if self.type == "weak":
            label = torch.zeros(self.n_labels, 1).to(mel_spec).long()  # [n_labels]
            assert len(self.filename_to_rows[filename]) == 1
            for label_name in any_row["event_labels"].split(","):
                label_id = self.label_name_to_id[label_name]
                label[label_id, 0] = 1
            # print("=" * 20)
            # print(filename, len(self.filename_to_rows[filename]), mel_spec.shape, label.shape)
            # print(self.mel_specs_df[self.mel_specs_df["filename"] == filename])
            # print(label)
            # print("=" * 20)
        elif self.type == "strong":
            label = torch.zeros(self.n_labels, out_frames).to(mel_spec).long()  # [n_labels, T]
            for row in self.filename_to_rows[filename]:
                label_id = self.label_name_to_id[row["event_label"]]
                ql = int(np.clip(np.round(row["onset"] / row["duration"] * mel_spec_len / self.out_n_frames_scale), 0, out_frames - 1))
                qr = int(np.clip(np.round(row["offset"] / row["duration"] * mel_spec_len / self.out_n_frames_scale), 0, out_frames - 1))
                assert 0 <= ql <= qr < out_frames
                label[label_id, ql: qr + 1] = 1
            # print("=" * 20)
            # print(filename, len(self.filename_to_rows[filename]), mel_spec.shape, label.shape)
            # print(self.mel_specs_df[self.mel_specs_df["filename"] == filename])
            # for row in label:
            #     print("".join(map(str, row.tolist())))
            # print("=" * 20)
        elif self.type == "unlabel":
            label = torch.zeros(self.n_labels, 1).to(mel_spec).long()
        else:
            raise ValueError(f"Can not recognize dataset type = {self.type}")

        output = {
            "mel_spec": (mel_spec, 1),  # [n_mels, T]
            "label": (label, 1),  # [n_labels, T] or [n_labels, 1],
            "len": (out_frames, 0)
        }

        if self.embeddings_root is not None:
            embedding_filename = os.path.join(self.embeddings_root, any_row["emb_filename"])
            embedding = torch.load(embedding_filename).to(mel_spec)  # [T, F]
            embedding = torch.transpose(embedding, 0, 1)  # [F, T]
            output["embedding"] = (embedding, 1)

        if self.id is not None:
            output["id"] = (self.id, 0)

        return output
