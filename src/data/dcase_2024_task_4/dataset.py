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
import random


class DCASE2024Task4PartDataset(Dataset):
    
    def __init__(
        self, 
        cfg, 
        label_name_to_id: Dict[str, int],
        out_n_frames_scale: int,
        features_extractor,
        part_id: int = None,
        is_validation_set: bool = False,
        features_type: str = "mel_spec",  # mel_spec | wav
        sr: int = 16_000,
        labels_subset: list = None,
        filter_out_labels_subset: dict = None,
    ):
        super().__init__()

        self.labels_subset = labels_subset
        self.labels_subset_mask = None
        if labels_subset is not None:
            self.labels_subset_mask = torch.zeros(len(label_name_to_id)).bool()
            for l in labels_subset:
                self.labels_subset_mask[label_name_to_id[l]] = True

        self.type = cfg.type
        self.root = os.environ["SED_DATA_ROOT_DIR"]

        self.sub_parts = []
    
        for sub_part in cfg.sub_parts:
            meta_info_tsv_path = os.path.join(self.root, sub_part.meta)
            audio_root = os.path.join(self.root, sub_part.audio_dir)
            mel_specs_root = os.path.join(self.root, sub_part.mel_specs_dir)

            df = pd.read_csv(meta_info_tsv_path, sep="\t")
            if os.environ.get("DEBUG", False):
                df["duration"] = 10
            else:
                df = df[df.parallel_apply(lambda x: os.path.exists(os.path.join(audio_root, x["filename"])), axis=1)].reset_index(drop=True)
                df["duration"] = df.parallel_apply(lambda x: librosa.get_duration(path=os.path.join(audio_root, x["filename"])), axis=1)

            filenames = list(map(lambda f: os.path.join(self.root, sub_part.audio_dir, f), set(df["filename"])))
            filenames = list(sorted(filter(lambda f: os.path.exists(f), filenames)))

            print(f"Found {len(filenames)} in sub_part: {sub_part}, df size = {len(df)}", flush=True)

            filename_to_rows = defaultdict(list)
            for row in df.iloc:
                filename_to_rows[row["filename"]].append(row)
            
            embeddings_root = None
            if "embeddings_dir" in sub_part and sub_part.embeddings_dir is not None:
                embeddings_root = os.path.join(self.root, sub_part.embeddings_dir)

            pseudo_labels_root = None
            if "pseudo_labels" in sub_part and sub_part.pseudo_labels is not None:
                pseudo_labels_root = os.path.join(self.root, sub_part.pseudo_labels)

            if filter_out_labels_subset is not None:
                if filter_out_labels_subset["by"] == "pseudo_labels":
                    positives, negatives = [], []
                    for f in filenames:
                        if self.check_labels_subset_by_pseudo_labels(f, filename_to_rows, pseudo_labels_root, filter_out_labels_subset["thr"]):
                            positives.append(f)
                        else:
                            negatives.append(f)

                    neg_ratio = filter_out_labels_subset.get("neg_ratio", 0.0)
                    neg_size = int(neg_ratio * len(positives))
                    neg_size = min(neg_size, len(negatives))
                    
                    random.shuffle(negatives)
                    filenames = positives + negatives[:neg_size]

                    print(f"Filtering: pos = {len(positives)}, neg = {len(negatives)}, neg_size = {neg_size}")
                else:
                    raise NotImplementedError(f"Unrecognized filter_out_labels_subset: {filter_out_labels_subset}")

            filenames_set = set([os.path.basename(f) for f in filenames])
            filename_to_rows = {k: v for k, v in filename_to_rows.items() if k in filenames_set}

            print(f"Final number of files in sub_part [{sub_part}] : {len(filename_to_rows)}")

            self.sub_parts.append({
                "meta_info_tsv_path": meta_info_tsv_path,
                "df": df,
                "filenames": filenames,
                "filename_to_rows": filename_to_rows,
                "audio_root": audio_root,
                "mel_specs_root": mel_specs_root,
                "embeddings_root": embeddings_root,
                "pseudo_labels_root": pseudo_labels_root,
            })

        self.label_name_to_id = label_name_to_id
        self.n_labels = max(self.label_name_to_id.values()) + 1  # some of the keys may be mapped into the same class
        self.labels = [None for _ in range(self.n_labels)]
        for label_name, label_id in label_name_to_id.items():
            self.labels[label_id] = label_name  # store one of the names for given class

        self.out_n_frames_scale = out_n_frames_scale
        self.features_extractor = features_extractor
        self.part_id = part_id
        self.is_validation_set = is_validation_set
        self.features_type = features_type
        self.sr = sr

    def check_labels_subset_by_pseudo_labels(self, abs_filename, filename_to_rows, pseudo_labels_root, thr):
        filename = os.path.basename(abs_filename)
        any_row = filename_to_rows[filename][0]

        pseudo_labels_full_path = os.path.join(pseudo_labels_root, any_row["pseudo_strong_logits"])  # [T2, n_labels]
        pseudo_labels = torch.tensor(torch.load(pseudo_labels_full_path))  # [T, n_labels]
        pseudo_labels = torch.transpose(pseudo_labels, 0, 1)  # [n_labels, T2]
        pseudo_labels = pseudo_labels.unsqueeze(dim=0)  # [1, n_labels, T2]
        pseudo_labels = pseudo_labels.squeeze(dim=0)  # [n_labels, T]
        pseudo_labels = F.sigmoid(pseudo_labels)        
        mask = pseudo_labels.mean(dim=1) > thr  # [n_labels]

        return (mask & self.labels_subset_mask).any().item()

    def get_labels(self):
        return list(self.labels_subset) if self.labels_subset is not None else self.labels

    def get_sub_part_id(self, idx):
        for i, sub_part in enumerate(self.sub_parts):
            if idx < len(sub_part["filenames"]):
                return i, idx
            idx -= len(sub_part["filenames"])

    def get_meta_info(self, idx):
        sub_part_id, idx = self.get_sub_part_id(idx)
        filename = os.path.basename(self.sub_parts[sub_part_id]["filenames"][idx])
        return self.sub_parts[sub_part_id]["filename_to_rows"][filename]

    def __len__(self):
        return sum(len(sub_part["filenames"]) for sub_part in self.sub_parts)

    def __getitem__(self, idx):
        sub_part_id, idx = self.get_sub_part_id(idx)
        abs_filename = self.sub_parts[sub_part_id]["filenames"][idx]
        filename = os.path.basename(abs_filename)

        any_row = self.sub_parts[sub_part_id]["filename_to_rows"][filename][0]

        if self.features_type == "mel_spec":
            features_full_path = os.path.join(self.sub_parts[sub_part_id]["mel_specs_root"], any_row["features_filename"])
            features = torch.load(features_full_path)  # [n_mels, T]
            if not self.is_validation_set:
                features = self.features_extractor.apply_aug(features)
        elif self.features_type == "wav":
            features_full_path = os.path.join(self.sub_parts[sub_part_id]["audio_root"], any_row["filename"])
            features, orig_sr = torchaudio.load(features_full_path)  # [n_channels, T]
            features = torchaudio.functional.resample(features, orig_freq=orig_sr, new_freq=self.sr)  # [n_channels, T]
            features = features[0].unsqueeze(dim=0)  # [1, T]
        else:
            raise Exception(f"Unrecofnized features type: {self.features_type}")

        features_len = features.shape[1]
        out_frames = int(np.round(features_len / self.out_n_frames_scale))

        if self.type == "weak":
            label = torch.zeros(self.n_labels, out_frames).to(features.device).long()  # [n_labels, 1]
            assert len(self.sub_parts[sub_part_id]["filename_to_rows"][filename]) == 1
            for label_name in any_row["event_labels"].split(","):
                label_id = self.label_name_to_id[label_name]
                label[label_id, :] = 1

            mask = label.squeeze(dim=1)  # [n_labels]
        elif self.type == "strong":
            label = torch.zeros(self.n_labels, out_frames).to(features.device).long()  # [n_labels, T]
            for row in self.sub_parts[sub_part_id]["filename_to_rows"][filename]:
                label_id = self.label_name_to_id.get(row["event_label"], None)
                if label_id is None:
                    continue
                ql = int(np.clip(np.round(row["onset"] / row["duration"] * out_frames), 0, out_frames - 1))
                qr = int(np.clip(np.round(row["offset"] / row["duration"] * out_frames), 0, out_frames - 1))
                assert 0 <= ql <= qr < out_frames
                label[label_id, ql: qr + 1] = 1

            mask = (label.max(dim=1).values > 0).long()  # [n_labels]
        elif self.type == "unlabel":
            label = torch.zeros(self.n_labels, out_frames).to(features.device).long()  # [n_labels, T]
            mask = torch.ones_like(label[:, 0])  # [b_labels]
        elif self.type == "pseudo_strong":
            pseudo_labels_full_path = os.path.join(self.sub_parts[sub_part_id]["pseudo_labels_root"], any_row["pseudo_strong_logits"])  # [T2, n_labels]
            pseudo_labels = torch.tensor(torch.load(pseudo_labels_full_path)).to(features)  # [T, n_labels]
            pseudo_labels = torch.transpose(pseudo_labels, 0, 1)  # [n_labels, T2]
            pseudo_labels = pseudo_labels.unsqueeze(dim=0)  # [1, n_labels, T2]
            pseudo_labels = F.interpolate(pseudo_labels, out_frames)  # [1, n_labels, T]
            pseudo_labels = pseudo_labels.squeeze(dim=0)  # [n_labels, T]
            pseudo_labels = F.sigmoid(pseudo_labels)
            label = pseudo_labels
            
            mask = (pseudo_labels > 0.5).any(dim=1).long()  # [n_labels]
        else:
            raise ValueError(f"Can not recognize dataset type = {self.type}")

        if self.labels_subset_mask is not None:
            label = label[self.labels_subset_mask]

        output = {
            self.features_type: (features, COLLATE_TYPE.TORCH_PAD),  # [n_mels, T]
            "label": (label, COLLATE_TYPE.TORCH_PAD),                # [n_labels, T] or [n_labels, 1],
            "out_frames": (out_frames, COLLATE_TYPE.TORCH_NO_PAD),
            "part_id": (self.part_id, COLLATE_TYPE.TORCH_NO_PAD),
            "filename": (abs_filename, COLLATE_TYPE.LIST_NO_PAD),
            "mask": (mask.bool(), COLLATE_TYPE.LIST_NO_PAD),
            "mix_duration_sec": (torch.tensor(any_row["duration"]), COLLATE_TYPE.TORCH_NO_PAD),
            "length": (features.shape[-1], COLLATE_TYPE.TORCH_NO_PAD),
        }

        if self.sub_parts[sub_part_id]["embeddings_root"] is not None:
            embeddings_full_path = os.path.join(self.sub_parts[sub_part_id]["embeddings_root"], os.path.splitext(any_row["filename"])[0] + ".pt")
            embeddings = torch.load(embeddings_full_path)  # [T, F]
            embeddings = torch.transpose(embeddings, 0, 1)  # [F, T]
            output["embeddings"] = (embeddings, COLLATE_TYPE.TORCH_PAD)  # [F, T]

        if "onset" in any_row:
            label = torch.zeros(self.n_labels, out_frames).to(features.device).long()  # [n_labels, T]
            for row in self.sub_parts[sub_part_id]["filename_to_rows"][filename]:
                label_id = self.label_name_to_id.get(row["event_label"], None)
                if label_id is None:
                    continue
                ql = int(np.clip(np.round(row["onset"] / row["duration"] * out_frames), 0, out_frames - 1))
                qr = int(np.clip(np.round(row["offset"] / row["duration"] * out_frames), 0, out_frames - 1))
                assert 0 <= ql <= qr < out_frames
                label[label_id, ql: qr + 1] = 1
            
            output["real_label"] = (label, COLLATE_TYPE.TORCH_PAD)

        return output


class DCASE2024Task4Dataset(Dataset):
    
    def __init__(
        self, 
        features_extractor,
        dataset_id,
        data_config_path, 
        out_n_frames_scale: int,
        batch_parts,
        is_validation_set: bool = False,
        features_type: str = "mel_spec",
        sr: int = 16_000,
        labels_subset: list = None,
        filter_out_labels_subset: dict = None,
    ):
        super().__init__()
        self.features_extractor = features_extractor
        self.dataset_id = dataset_id

        self.out_n_frames_scale = out_n_frames_scale
        self.batch_parts = batch_parts
        self.is_validation_set = is_validation_set
        self.features_type = features_type
        self.sr = sr

        if data_config_path is not None:
            self.data_cfg = OmegaConf.load(data_config_path)

            self.parts_datasets_list = [
                DCASE2024Task4PartDataset(
                    cfg=self.data_cfg.parts[batch_part.name],
                    label_name_to_id=self.data_cfg.label_name_to_id,
                    out_n_frames_scale=self.out_n_frames_scale,
                    features_extractor=self.features_extractor,
                    part_id=i,
                    is_validation_set=self.is_validation_set,
                    features_type=self.features_type,
                    sr=self.sr,
                    labels_subset=labels_subset,
                    filter_out_labels_subset=filter_out_labels_subset,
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
