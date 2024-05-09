import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
import shutil


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-scores", type=str, required=True)
    parser.add_argument("--ours-scores", type=str, required=True)
    parser.add_argument("--save-scores", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    baseline_tsvs = set(os.listdir(args.baseline_scores))
    ours_tsvs = set(os.listdir(args.ours_scores))
    
    assert ours_tsvs == (baseline_tsvs & ours_tsvs)
    os.makedirs(args.save_scores, exist_ok=True)
    
    for f in ours_tsvs:
        shutil.copy(
            os.path.join(args.baseline_scores, f),
            os.path.join(args.save_scores, f)
        )


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
