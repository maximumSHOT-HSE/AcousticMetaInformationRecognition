import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations-dir", type=str, required=True)
    parser.add_argument("--save-meta-file-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    dfs = []
    for bg in os.listdir(args.annotations_dir):
        bg_metas_dir = os.path.join(args.annotations_dir, bg)
        for bg_meta_file_path in os.listdir(bg_metas_dir):
            bg_meta_file_path = os.path.join(bg_metas_dir, bg_meta_file_path)
            df = pd.read_csv(bg_meta_file_path, sep="\t", header=None).rename(
                columns={0: "onset", 1: "offset", 2: "event_label", 3: "soft_label"}
            )
            audio_dir_path = bg[len("soft_labels_"):]
            wav_path = os.path.join(
                audio_dir_path,
                os.path.splitext(os.path.basename(bg_meta_file_path))[0] + ".wav"
            )
            df["filename"] = wav_path
            df = df[list(df.columns)[-1:] + list(df.columns)[:-1]]
            dfs.append(df)
    df = pd.concat(dfs).reset_index()
    df.to_csv(args.save_meta_file_path, sep="\t", index=False)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
