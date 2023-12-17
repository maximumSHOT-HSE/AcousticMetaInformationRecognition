import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from sklearn.model_selection import GroupKFold


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-csv-path", type=str, required=True)
    parser.add_argument("--k-folds", type=int, required=True)
    parser.add_argument("--dst-csv-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    df = pd.read_csv(args.src_csv_path, sep="\t")
    df["city"] = df.apply(lambda x: x["identifier"].split("-")[0], axis=1)
    df["group_key"] = df.apply(lambda x: f"{x['city']}-{x['source_label']}", axis=1)
    fold_id = np.full(len(df), fill_value=-1)
    for i, (train_indice, dev_indices) in enumerate(GroupKFold(n_splits=args.k_folds).split(df, groups=df["group_key"])):
        fold_id[dev_indices] = i
    df["fold_id"] = fold_id
    df.to_csv(args.dst_csv_path, index=False, sep="\t")


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
