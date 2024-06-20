import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from sklearn.utils import shuffle
import shutil


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-tsv-path", type=str, required=True)
    parser.add_argument("--src-audio-dir", type=str, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--n-examples-per-label", type=int, required=False, default=10)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    df = pd.read_csv(args.manifest_tsv_path, sep="\t")
        
    for label, group_df in df.groupby("scene_label"):
        group_df = shuffle(group_df).head(args.n_examples_per_label)
        label_save_dir = os.path.join(args.save_dir, label)
        os.makedirs(label_save_dir, exist_ok=True)
        for row in group_df.iloc:
            src_wav_path = os.path.join(args.src_audio_dir, row["filename"])
            tgt_wav_path = os.path.join(label_save_dir, row["filename"])
            shutil.copy(src_wav_path, tgt_wav_path)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
