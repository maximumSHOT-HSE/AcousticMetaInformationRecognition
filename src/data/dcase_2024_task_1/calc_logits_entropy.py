import os
from tqdm import tqdm
tqdm.pandas()
import pandas as pd
import numpy as np
import json
import sys
import argparse
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-tsv-path", type=str, required=True)
    parser.add_argument("--tgt-tsv-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    df = pd.read_csv(args.src_tsv_path, sep="\t")
    
    def calc_entropy(x):
        logits = torch.tensor(eval(x["weak_pred_logits"]))
        probs = F.softmax(logits)
        return -(probs * (probs + 1e-9).log()).sum().item()

    df["logits_entropy"] = df.progress_apply(calc_entropy, axis=1)
    print(df.describe())
    print(np.percentile(df["logits_entropy"], q=33))
    print(np.percentile(df["logits_entropy"], q=67))
    df.to_csv(args.tgt_tsv_path, sep="\t", index=False)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
