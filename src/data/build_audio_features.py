import os
from tqdm import tqdm
from tqdm.contrib.concurrent import process_map
import pandas as pd
import numpy as np
import json
import sys
import argparse
import torch
import torchaudio
import torchaudio.functional as F
import torchaudio.transforms as T
import librosa
import matplotlib.pyplot as plt


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-wavs-dir-path", type=str, required=True)
    parser.add_argument("--src-wavs-manifest-tsv-path", type=str, required=True)
    parser.add_argument("--tgt-features-dir-path", type=str, required=True)
    parser.add_argument("--tgt-features-manifest-tsv-path", type=str, required=True)
    parser.add_argument("--n-threads", type=int, required=False, default=4)
    return parser


def parse_args():
    return get_parser().parse_args()


def build_mel_spectrogram(wav_path: str) -> torch.tensor:
    """
    Returns:
        mel_spec: torch.tensor of shape [n_mels, T]
    """
    sig, sr = librosa.load(wav_path, sr=16_000)
    sig = torch.tensor(sig)
    mel_spec = T.MelSpectrogram(
        sample_rate=16_000,
        n_fft=2048,
        win_length=2048,
        hop_length=160,
        n_mels=128
    )(sig)
    return mel_spec


def FUNC(params):
    wav_path, mel_spec_path = params
    mel_spec = build_mel_spectrogram(wav_path)
    torch.save(mel_spec, mel_spec_path)


def main(args):
    df = pd.read_csv(args.src_wavs_manifest_tsv_path, sep="\t")
    os.makedirs(args.tgt_features_dir_path, exist_ok=True)
    df["features_filename"] = df.apply(
        lambda x: os.path.splitext(x["filename"])[0] + ".npy",
        axis=1
    )

    params = []
    for row in df.iloc:
        wav_path = os.path.join(args.src_wavs_dir_path, row["filename"])
        mel_spec_path = os.path.join(args.tgt_features_dir_path, row["features_filename"])
        if os.path.exists(wav_path):
            os.makedirs(os.path.dirname(mel_spec_path), exist_ok=True)
            params.append((wav_path, mel_spec_path))

    params = list(set(params))
    process_map(FUNC, params, max_workers=args.n_threads, chunksize=1)
    df.to_csv(args.tgt_features_manifest_tsv_path, sep="\t", index=False)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
