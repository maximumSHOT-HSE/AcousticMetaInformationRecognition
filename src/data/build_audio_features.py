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
from pandarallel import pandarallel
pandarallel.initialize(nb_workers=8, progress_bar=True)
import multiprocessing as mp


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-wavs-dir-path", type=str, required=True)
    parser.add_argument("--src-wavs-manifest-tsv-path", type=str, required=True)
    parser.add_argument("--tgt-features-dir-path", type=str, required=True)
    parser.add_argument("--tgt-features-manifest-tsv-path", type=str, required=True)
    parser.add_argument("--sr", type=int, required=False, default=16000)
    parser.add_argument("--n-fft", type=int, required=False, default=320)
    parser.add_argument("--win-length", type=int, required=False, default=320)
    parser.add_argument("--hop-length", type=int, required=False, default=160)
    parser.add_argument("--n-mels", type=int, required=False, default=64)
    return parser


def parse_args():
    return get_parser().parse_args()


def build_mel_spectrogram(wav_path, sr, n_fft, win_length, hop_length, n_mels) -> torch.tensor:
    sig, _ = librosa.load(wav_path, sr=sr)
    mel_spec = librosa.feature.melspectrogram(
        y=sig,
        sr=sr,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        n_mels=n_mels
    )
    mel_spec = torch.tensor(mel_spec)
    return mel_spec  # [n_mels, T]


def FUNC(params):
    wav_path, mel_spec_path, sr, n_fft, win_length, hop_length, n_mels = params
    mel_spec = build_mel_spectrogram(wav_path, sr, n_fft, win_length, hop_length, n_mels)
    torch.save(mel_spec, mel_spec_path)


def main(args):
    df = pd.read_csv(args.src_wavs_manifest_tsv_path, sep="\t")
    os.makedirs(args.tgt_features_dir_path, exist_ok=True)
    df["features_path"] = df.parallel_apply(
        lambda x: os.path.abspath(
            os.path.splitext(
                os.path.join(
                    args.tgt_features_dir_path,
                    os.path.relpath(x["wav_path"], args.src_wavs_dir_path)
                )
            )[0] + ".pt"
        ),
        axis=1
    )

    dirs = set()
    for row in tqdm(df.iloc, total=len(df), desc="Collect dirs for creating them"):
        dirs.add(os.path.dirname(row["features_path"]))
    
    for dir in dirs:
        os.makedirs(dir, exist_ok=True)

    params = []
    for row in tqdm(df.iloc, total=len(df), desc="Collect params for building features"):
        params.append((row["wav_path"], row["features_path"], args.sr, args.n_fft, args.win_length, args.hop_length, args.n_mels))

    for param in tqdm(params):
        FUNC(param)

    df.to_csv(args.tgt_features_manifest_tsv_path, sep="\t", index=False)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
