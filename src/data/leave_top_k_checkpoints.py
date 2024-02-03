import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from src.data.calc_metrics_from_tb import get_ranked_list_of_checkpoints_by_metric_from_tb


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir-path", type=str, required=True)
    parser.add_argument("--top-k", type=int, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    checkpoints_dir = os.path.join(args.exp_dir_path, "checkpoints")
    log_dir = os.path.join(args.exp_dir_path, "logs")
    
    assert os.path.exists(checkpoints_dir)
    assert os.path.exists(log_dir)
    
    top_k_checkpoints_paths = get_ranked_list_of_checkpoints_by_metric_from_tb(
        logdir=log_dir,
        metric_name="f1_score",
        top_k=args.top_k
    )
    
    print("=" * 30)
    print("Left checkpoints")
    for x in top_k_checkpoints_paths:
        print(x)
    print("=" * 30)
    print("Checkpoints to be deleted")
    for y in os.listdir(checkpoints_dir):
        y = os.path.abspath(os.path.join(checkpoints_dir, y))
        if y not in top_k_checkpoints_paths:
            print("\t", y)
            os.remove(y)        


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
