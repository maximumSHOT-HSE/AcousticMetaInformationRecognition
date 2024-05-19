import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
import librosa

from pandarallel import pandarallel
pandarallel.initialize(progress_bar=True, nb_workers=8)


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-manifest-tsv-path", type=str, required=True)
    parser.add_argument("--src-wavs-dir-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    df = pd.read_csv(args.src_manifest_tsv_path, sep="\t")
    df["duration"] = df.filename.parallel_apply(lambda x: librosa.get_duration(path=os.path.join(args.src_wavs_dir_path, x)))
    df.to_csv(args.src_manifest_tsv_path, sep="\t", index=False)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
