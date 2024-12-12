import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
import torch
import torchaudio
from collections import defaultdict


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-tsv", type=str, required=True)
    parser.add_argument("--wavs-dir", type=str, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    df = pd.read_csv(args.manifest_tsv, sep="\t")

    df = df[~df["event_label"].isna()]
    event_labels = list(set(df["event_label"]))
    n = len(event_labels)

    event_label_to_id = {l: i for i, l in enumerate(event_labels)}

    for l in event_labels:
        save_dir = os.path.join(args.save_dir, l)
        os.makedirs(save_dir, exist_ok=True)

    os.makedirs(os.path.join(args.save_dir, "noise"), exist_ok=True)

    data = defaultdict(list)

    def get_segments(mask, duration_sec):
        i = 0
        mask_len = len(mask)
        segments = []

        while i < mask_len:
            if mask[i] == 0:
                i += 1
                continue
            j = i
            while j < mask_len and mask[j] == 1:
                j += 1
            # [i, j)
            segments.append(((i / mask_len) * duration_sec, (j - 1) / mask_len * duration_sec))
            i = j
        
        return segments

    def add_sample(mask_sample, event_label, wav, duration_sec):
        if mask_sample.float().mean() > 0.1:
            wav_sample = wav.clone()
            wav_sample[~mask_sample] = 0.0
            savefile = os.path.join(
                args.save_dir, event_label,
                f"{os.path.splitext(filename)[0]}.{event_label}.wav"
            )    
            torchaudio.save(savefile, wav_sample.unsqueeze(dim=0), sr, format="wav")

            data["filename"].append(os.path.basename(savefile))
            data["event_label"].append(event_label)
            data["segments"].append(get_segments(mask_sample, duration_sec))
            data["duration"].append(duration)

    for filename, fdf in tqdm(df.groupby("filename"), total=len(set(df["filename"]))):
        if not os.path.exists(os.path.join(args.wavs_dir, filename)):
            continue

        wav, sr = torchaudio.load(os.path.join(args.wavs_dir, filename))
        wav = wav.mean(dim=0)  # [T]

        T = len(wav)
        duration = T / sr
        mask = torch.zeros((n, T), dtype=bool)

        for row in fdf.iloc:
            event_id = event_label_to_id[row["event_label"]]
            l = int(round(row["onset"] / duration * T))
            r = int(round(row["offset"] / duration * T))
            l = max(l, 0)
            r = min(r, T - 1)
            if l <= r:
                mask[event_id, l: r] = 1

        mask_lt_one = mask.sum(dim=0) <= 1
        
        for i, l in enumerate(event_labels):
            mask_l = mask_lt_one & mask[i]
            add_sample(mask_l, l, wav, duration)

        mask_noise = mask.sum(dim=0) == 0
        add_sample(mask_noise, "noise", wav, duration)

    tgt_df = pd.DataFrame.from_dict(data)
    tgt_df.to_csv(os.path.join(args.save_dir, "manifest.tsv"), sep="\t", index=False)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2), flush=True)
    main(args)
