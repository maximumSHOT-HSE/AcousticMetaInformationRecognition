import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from sklearn.model_selection import train_test_split


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-tsv", type=str, required=True)
    parser.add_argument("--train-size", type=float, required=False, default=0.8)
    parser.add_argument("--seed", type=int, required=False, default=100)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    df = pd.read_csv(args.manifest_tsv, sep="\t")
    train_df, test_df = train_test_split(df, train_size=args.train_size, random_state=args.seed, shuffle=True)
    
    train_df.to_csv(os.path.splitext(args.manifest_tsv)[0] + ".train.tsv", sep="\t", index=False)
    test_df.to_csv(os.path.splitext(args.manifest_tsv)[0] + ".test.tsv", sep="\t", index=False)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
