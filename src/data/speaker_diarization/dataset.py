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


class SpeakerDiarizationPartDataset(Dataset):
    
    def __init__(
        self, 
        cfg,
        out_n_frames_scale,
        features_extractor,
        part_id: int = None,
        is_validation_set: bool = False,
        sr: int = 16_000
    ):
        super().__init__()

        self.root = os.environ["SD_DATA_ROOT_DIR"]

        self.out_n_frames_scale = out_n_frames_scale

        self.mix_audio_root = os.path.join(self.root, cfg["mix"]["audio"])
        self.mix_mel_specs_root = os.path.join(self.root, cfg["mix"]["mel_spec"])
        
        self.single_audio_roots = [os.path.join(self.root, r["audio"]) for r in cfg["single"]]
        self.single_mel_specs_root = [os.path.join(self.root, r["mel_spec"]) for r in cfg["single"]]

        self.mix_filenames = set(os.listdir(self.mix_audio_root))
        self.single_filenames = [set(os.listdir(r)) for r in self.single_audio_roots]
        
        self.filenames = list(sorted(set.intersection(*([self.mix_filenames] + self.single_filenames))))
        print(f"Found {len(self.filenames)} filenames")

        self.rttm_path = os.path.join(self.root, cfg["meta"]["rttm"])
        self.fid_to_speech_segments = self.parse_rttm(self.rttm_path)

        self.features_extractor = features_extractor
        self.part_id = part_id
        self.is_validation_set = is_validation_set
        self.sr = sr

    def parse_rttm(self, rttm_path):
        fid_to_speech_segments = defaultdict(list)
        
        with open(rttm_path, "r") as fd:
            for line in fd:
                parts = [p for p in line.split(" ") if len(p) > 0]
                fid = f"{parts[7]}-{parts[1]}"
                l_sec = float(parts[3])
                r_sec = l_sec + float(parts[4])
                fid_to_speech_segments[fid].append((l_sec, r_sec))
                
        for i, f in enumerate(self.filenames):
            fid = os.path.splitext(f)[0].split("_")[-1]
            assert fid in fid_to_speech_segments, f"{f} .. {fid}"
        
        for fid, speech_segments in fid_to_speech_segments.items():
            for l, r in speech_segments:
                assert l <= r
            for i in range(1, len(speech_segments)):
                assert speech_segments[i - 1][1] <= speech_segments[i][0]
        
        return fid_to_speech_segments

    def __len__(self):
        return len(self.filenames)

    def load_audio(self, filename: str) -> torch.tensor:
        x, sr = torchaudio.load(filename)
        duration_sec = len(x[0]) / sr
        x = torchaudio.functional.resample(x, orig_freq=sr, new_freq=self.sr)
        return x[0], duration_sec  # [T]

    def __getitem__(self, idx):
        mix_audio_full_path = os.path.join(self.mix_audio_root, self.filenames[idx])
        single_audio_paths = [os.path.join(r, self.filenames[idx]) for r in self.single_audio_roots]

        mix_audio_features, mix_duration = self.load_audio(mix_audio_full_path)  # [T]
        mix_audio_features = mix_audio_features.unsqueeze(dim=0)   # [1, T] for collating
        single_audio_features = torch.stack([self.load_audio(p)[0] for p in single_audio_paths])  # [n_spk, T]

        T = mix_audio_features.shape[1]
        assert T == single_audio_features.shape[1]

        n_spk = single_audio_features.shape[0]

        fids = os.path.splitext(os.path.basename(mix_audio_full_path))[0].split("_")

        mix_mel_spec_full_path = os.path.join(self.mix_mel_specs_root, os.path.splitext(os.path.basename(mix_audio_full_path))[0] + ".npy")
        mix_mel_spec = torch.load(mix_mel_spec_full_path)  # [n_mels, T]
        
        mel_spec_len = mix_mel_spec.shape[1]
        out_len = int(np.round(mel_spec_len / self.out_n_frames_scale))
        
        if os.environ.get("VERBOSE", False):
            print("=" * 100)
            print(f"mix_duration = {mix_duration}")
            print(f"mel_spec_len = {mel_spec_len}")
            print(f"out_len = {out_len}")

        label = torch.zeros(n_spk, out_len).to(mix_mel_spec.device).long()
        for spk_id, (sap, fid) in enumerate(zip(single_audio_paths, fids)):
            if os.environ.get("VERBOSE", False):
                print(f"spk_id = {spk_id}")
                print(f"sap = {sap}")
                print(f"fid = {fid}")

            for l, r in self.fid_to_speech_segments[fid]:
                if os.environ.get("VERBOSE", False):
                    print(f"\t[{l} .. {r}]")

                r = min(r, mix_duration)
                if l > r:
                    continue
                l_out = int(np.clip(np.round((l / mix_duration) * out_len), 0, out_len - 1))
                r_out = int(np.clip(np.round((r / mix_duration) * out_len), 0, out_len - 1))

                if os.environ.get("VERBOSE", False):
                    print(f"\tout = [{l_out} .. {r_out}]")

                if l_out <= r_out:
                    label[spk_id, l_out: r_out + 1] = 1

        overlap = label.min(dim=0).values.float().mean()

        output = {
            "mix": (mix_audio_features, COLLATE_TYPE.TORCH_PAD),
            "mix_duration_sec": (torch.tensor(mix_duration), COLLATE_TYPE.TORCH_NO_PAD),
            # "single": (single_audio_features, COLLATE_TYPE.TORCH_PAD),
            "part_id": (torch.tensor(self.part_id), COLLATE_TYPE.TORCH_NO_PAD),
            "mel_spec": (mix_mel_spec, COLLATE_TYPE.TORCH_PAD),
            "mel_spec_length": (torch.tensor(mel_spec_len), COLLATE_TYPE.TORCH_NO_PAD),
            "label": (label, COLLATE_TYPE.TORCH_PAD),
            "overlap": (overlap, COLLATE_TYPE.TORCH_NO_PAD),
        }

        if os.environ.get("VERBOSE", False):
            print(f"mix_audio_full_path = {mix_audio_full_path}")
            print(f"single_audio_paths = {single_audio_paths}")
            print(f"overlap = {overlap}")
            print(f"label = {label.shape}")
            print(f"fids = {fids}")
            print(f"rttm_path = {self.rttm_path}")
            for i in range(label.shape[0]):
                for j in range(label.shape[1]):
                    print(label[i, j].item(), end="")
                print()
            print("=" * 100)

        return output


class SpeakerDiarizationDataset(Dataset):

    def __init__(
        self,
        features_extractor,
        dataset_id,
        data_config_path,
        out_n_frames_scale,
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
                SpeakerDiarizationPartDataset(
                    cfg=self.data_cfg.parts[batch_part.name],
                    out_n_frames_scale=out_n_frames_scale,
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
