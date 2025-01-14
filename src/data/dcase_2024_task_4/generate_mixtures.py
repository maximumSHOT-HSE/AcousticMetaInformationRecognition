import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
import torch
import torchaudio
import hashlib
from collections import defaultdict


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splitted-dir", type=str, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--n-samples", type=int, required=True)
    parser.add_argument("--max-n-events-per-sample", type=int, required=False, default=3)
    parser.add_argument("--seed", type=int, required=False, default=100)
    parser.add_argument("--sr", type=int, required=False, default=16_000)
    return parser


def parse_args():
    return get_parser().parse_args()


def load_wav(f, sr):
    wav, orig_sr = torchaudio.load(f)
    return torchaudio.functional.resample(wav, orig_freq=orig_sr, new_freq=sr).mean(dim=0)  # [T]


def main(args):
    with open(os.path.join(args.save_dir, "args.json"), "w") as fd:
        json.dump(vars(args), fd, indent=2)
    
    events_types = [
        d for d in os.listdir(args.splitted_dir) 
        if d != "noise" and os.path.isdir(os.path.join(args.splitted_dir, d))
    ]
    events_types.sort()
    
    event_type_to_filenames = {
        t: [
            os.path.abspath(os.path.join(args.splitted_dir, t, f))
            for f in os.listdir(os.path.join(args.splitted_dir, t))
        ]
        for t in events_types + ["noise"]
    }
    
    assert os.path.isdir(os.path.join(args.splitted_dir, "noise"))
    assert args.max_n_events_per_sample <= len(events_types)

    np.random.seed(args.seed)

    df = pd.read_csv(os.path.join(args.splitted_dir, "manifest.tsv"), sep="\t")
    tf_to_row = {}
    for row in df.iloc:
        k = (row["event_label"], row["filename"])
        assert k not in tf_to_row
        tf_to_row[k] = row

    data = defaultdict(list)
    
    mix_wavs_dir = os.path.join(args.save_dir, "wavs", "mix")
    os.makedirs(mix_wavs_dir, exist_ok=True)

    for _ in tqdm(range(args.n_samples)):
        n_events_per_sample = np.random.randint(low=1, high=args.max_n_events_per_sample + 1)
        events_types_per_sample = np.random.choice(a=events_types, size=n_events_per_sample, replace=False).tolist()
        add_noise = np.random.randint(low=0, high=2)
        if add_noise:
            events_types_per_sample.append("noise")

        filenames_to_mix = [np.random.choice(event_type_to_filenames[t], size=1)[0] for t in events_types_per_sample]
        tf_segments = [eval(tf_to_row[(t, os.path.basename(f))]["segments"]) for t, f in zip(events_types_per_sample, filenames_to_mix)]
        single_wavs = [load_wav(f, args.sr) for f in filenames_to_mix]

        T = max([len(wav) for wav in single_wavs])
        single_wavs = torch.stack([torch.cat((wav, torch.zeros(T - len(wav)).to(wav))) for wav in single_wavs])
        mix_wav = single_wavs.sum(dim=0)
        duration_sec = len(mix_wav) / args.sr
        
        mask = abs(single_wavs) > 1e-9
        mask_zeros = mask.sum(dim=0) == 0
        
        mask_wo_noise = mask
        if add_noise:
            mask_wo_noise[-1] = 0
        mask_overlap = mask_wo_noise.sum(dim=0) >= 2
        
        duration_zeros_sec = (mask_zeros.sum() / args.sr).item()
        duration_mask_overlap_sec = (mask_overlap.sum() / args.sr).item()

        mix_filename = hashlib.md5(repr(filenames_to_mix).encode("utf-8")).hexdigest() + ".wav"
        mix_filename = os.path.join(mix_wavs_dir, mix_filename)

        data["mix_filename"].append(mix_filename)
        data["events_types_per_sample"].append(events_types_per_sample)
        data["filenames_to_mix"].append(filenames_to_mix)
        data["tf_segments"].append(tf_segments)
        data["duration_sec"].append(duration_sec)
        data["duration_zeros_sec"].append(duration_zeros_sec)
        data["ratio_zeros"].append(duration_zeros_sec / duration_sec)
        data["duration_mask_overlap_sec"].append(duration_mask_overlap_sec)
        data["ratio_overlap"].append(duration_mask_overlap_sec / duration_sec)
        data["add_noise"].append(add_noise)
        data["mix_wav_shape"].append(mix_wav.shape)
        data["single_wavs_shape"].append(single_wavs.shape)

        torchaudio.save(
            mix_filename,
            mix_wav.unsqueeze(dim=0),
            args.sr,
            bits_per_sample=16,
            format="wav"
        )

    mix_df = pd.DataFrame.from_dict(data)
    mix_manifest_tsv_path = os.path.join(args.save_dir, "manifest.tsv")
    mix_df.to_csv(mix_manifest_tsv_path, sep="\t", index=False)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
