import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from omegaconf import OmegaConf
from collections import defaultdict, Counter
import librosa


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def pretty_print_counter(c):
    max_len = max(len(k) for k in c.keys())
    for k, v in sorted(c.items(), key=lambda x: x[1], reverse=True):
        print("\t", " " * (max_len - len(k)) + k, v)


def pretty_print_key_to_values_dict(c):
    max_len = max(len(k) for k in c.keys())
    stat_data = defaultdict(list)
    for k, v in sorted(c.items(), key=lambda x: x[1], reverse=True):
        stat_data["label"].append(k)
        stat_data["min"].append(round(np.min(v), 3))
        stat_data["max"].append(round(np.max(v), 3))
        stat_data["mean"].append(round(np.mean(v), 3))
        stat_data["std"].append(round(np.std(v), 3))
    print(pd.DataFrame.from_dict(stat_data))


def main(args):
    cfg = OmegaConf.load(args.cfg_path)
    cfg.data_root_dir = os.environ["SED_DATA_ROOT_DIR"]
    
    not_existed_wavs = []
    
    for part_name, part_params in cfg.parts.items():
        meta_file_path = os.path.join(cfg.data_root_dir, part_params["meta"])
        meta_df = pd.read_csv(meta_file_path, sep="\t").fillna("")
        
        durations = []
        for row in tqdm(meta_df.iloc, total=len(meta_df)):
            wav_path = os.path.join(cfg.data_root_dir, part_params["audio"], row["filename"])
            assert os.path.exists(wav_path), wav_path
            if len(durations) < 10:
                duration = librosa.get_duration(filename=wav_path)
                durations.append(duration)

        print()
        print("=" * 100)
        print(part_name)
        if "event_labels" in meta_df.columns:
            weak_lables_counter = Counter()
            for row in meta_df.iloc:
                weak_lables_counter += Counter(row["event_labels"].split(","))
            print("weak label counts")
            pretty_print_counter(weak_lables_counter)

        print(f"Duration")
        print(f"\t min={np.min(durations)}")
        print(f"\t max={np.max(durations)}")
        print(f"\tmean={np.mean(durations)}")
        print(f"\t std={np.std(durations)}")

        if "event_label" in meta_df.columns:
            pretty_print_counter(Counter(meta_df["event_label"]))
            
        if "onset" in meta_df.columns and "offset" in meta_df.columns:
            label_to_durations = defaultdict(list)
            for row in meta_df.iloc:
                duration = row["offset"] - row["onset"]
                label_to_durations[row["event_label"]].append(duration)
            pretty_print_key_to_values_dict(label_to_durations)
        
        print("=" * 100)
        print()
            


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
