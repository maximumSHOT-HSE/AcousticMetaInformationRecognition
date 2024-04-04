import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta-file-path", type=str, required=True)
    parser.add_argument("--audio-dir-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    df = pd.read_csv(args.meta_file_path, sep="\t")
    mask = df.apply(lambda x: os.path.exists(os.path.join(args.audio_dir_path, x["filename"])), axis=1)
    df_remain = df[mask]
    print(f"Remove {len(df) - len(df_remain)} rows")
    df_remain.to_csv(args.meta_file_path, sep="\t", index=False)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
