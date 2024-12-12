import os
from tqdm import tqdm
tqdm.pandas()
import pandas as pd
import numpy as np
import json
import sys
import argparse
from collections import defaultdict


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-tsv", type=str, required=True)
    parser.add_argument("--wavs-dir", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    df = pd.read_csv(args.manifest_tsv, sep="\t")
    event_types = list(set(df["event_label"]))
    n = len(event_types)
    overlap = np.zeros((n, n), dtype=float)
    cnt = np.zeros((n, n), dtype=float)
    for filename, fdf in tqdm(df.groupby("filename"), total=len(set(df["filename"]))):
        event_label_to_segs = defaultdict(list)
        for row in fdf.iloc:
            event_label_to_segs[row["event_label"]].append((row["onset"], row["offset"]))
        for i1, e1 in enumerate(event_types):
            for i2, e2 in enumerate(event_types):
                cnt[i1, i2] += 1
                for l1, r1 in event_label_to_segs[e1]:
                    for l2, r2 in event_label_to_segs[e2]:
                        l = max(l1, l2)
                        r = min(r1, r2)
                        overlap[i1, i2] += max(0, r - l)
        
    overlap = overlap / (cnt + 1e-9)
    overlap = np.round(overlap, 2)
    print(overlap)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
