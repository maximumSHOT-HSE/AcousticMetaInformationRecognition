import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-manifest-path", type=str, required=True)
    parser.add_argument("--src-wavs-dir", type=str, required=True)
    parser.add_argument("--save-missing-file-tsv-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    src_df = pd.read_csv(args.src_manifest_path, sep="\t")
    print(src_df)
    missing_files = list(set(src_df["filename"]) - set(os.listdir(args.src_wavs_dir)))
    missing_df = pd.DataFrame.from_dict({
        "filename": missing_files
    })
    print(missing_df)
    missing_df.to_csv(args.save_missing_file_tsv_path, sep="\t", index=False)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
