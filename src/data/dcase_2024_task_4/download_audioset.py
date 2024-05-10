import os
import sklearn.utils
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from omegaconf import OmegaConf
from dcase_util.containers import AudioContainer
import tempfile
import desed
from collections import Counter, defaultdict
import sklearn


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audioset-config-yaml-path", type=str, required=True)
    parser.add_argument("--src-audioset-csv-path", type=str, required=True)
    parser.add_argument("--save-manifest-tsv-path", type=str, required=True)
    parser.add_argument("--save-audio-dir", type=str, required=True)
    parser.add_argument("--max-over-min", type=float, required=False, default=3)
    parser.add_argument("--seed", type=int, required=False, default=100)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    # https://github.com/turpaultn/DESED/blob/master/desed/desed/download.py

    audioset_cfg = OmegaConf.load(args.audioset_config_yaml_path)
    audioset_df = pd.read_csv(args.src_audioset_csv_path, sep=", ")
    
    code_to_label_names = defaultdict(set)
    for label_name, codes in audioset_cfg.label_name_to_codes.items():
        if codes is None:
            continue
        for code in codes:
            code_to_label_names[code].add(label_name)

    np.random.seed(args.seed)
    audioset_df = sklearn.utils.shuffle(audioset_df)

    stat = Counter()
    for row in tqdm(audioset_df.iloc, total=len(audioset_df)):
        row_codes = set(row["event_labels"][1:-1].split(","))
        labels_set = set()
        for code in row_codes:
            labels_set |= code_to_label_names[code]
        stat += Counter(labels_set)

    min_freq = min(stat.values())
    max_freq = min(max(stat.values()), int(min_freq * args.max_over_min))
    
    current_stat = Counter()
    tgt_data_dict = defaultdict(list)
    
    F = Counter()
    
    for row in audioset_df.iloc:
        row_codes = set(row["event_labels"][1:-1].split(","))
        row_labels = set()
        for code in row_codes:
            row_labels |= code_to_label_names[code]
        ok = len(row_labels) > 0
        for label in row_labels:
            current_stat[label] += 1
            if current_stat[label] > max_freq:
                ok = 0
                break
        if ok:
            tgt_data_dict["filename"].append(f"Y{row['query_id']}_{row['onset']}_{row['offset']}.wav")
            tgt_data_dict["event_labels"].append(",".join(sorted(row_labels)))
            tgt_data_dict["onset"].append(row["onset"])
            tgt_data_dict["offset"].append(row["offset"])
            F += Counter(row_labels)
    
    tgt_df = pd.DataFrame.from_dict(tgt_data_dict)
    
    print(tgt_df)
    print(F)
    
    with tempfile.TemporaryDirectory() as tmpdirname:
        for row in tqdm(tgt_df.iloc, total=len(tgt_df)):
            desed.download._download_audioset_file(
                filename=row["filename"],
                result_dir=args.save_audio_dir,
                platform="youtube",
                tmp_folder=tmpdirname
            )

    tgt_df = tgt_df.drop(columns=["onset", "offset"])
    tgt_df.to_csv(args.save_manifest_tsv_path, sep="\t", index=False)
        

if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
