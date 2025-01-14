import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
import matplotlib.pyplot as plt
import seaborn as sns


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-tsv-path", type=str, required=True)
    parser.add_argument("--save-png-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    df = pd.read_csv(args.manifest_tsv_path, sep="\t")
    
    df["n_sounds"] = df.apply(lambda x: len(eval(x["events_types_per_sample"])), axis=1)

    # =======================================================================
    plt.cla()
    plt.clf()
    plt.figure(figsize=(5, 5))
    sns.histplot(df, x="ratio_zeros")
    plt.tight_layout()
    plt.savefig(f"{os.path.splitext(args.save_png_path)[0]}.ratio_zeros.png")

    # =======================================================================
    plt.cla()
    plt.clf()
    plt.figure(figsize=(5, 5))
    sns.histplot(df, x="ratio_overlap")
    plt.tight_layout()
    plt.savefig(f"{os.path.splitext(args.save_png_path)[0]}.ratio_overlap.png")

    # =======================================================================
    plt.cla()
    plt.clf()
    plt.figure(figsize=(5, 5))
    sns.histplot(df, x="n_sounds")
    plt.tight_layout()
    plt.savefig(f"{os.path.splitext(args.save_png_path)[0]}.n_sounds.png")
    


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
