import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-dir-path", type=str, required=True)
    parser.add_argument("--finished-exps", type=int, required=False, default=0)
    parser.add_argument("--tested-exps", type=int, required=False, default=0)
    return parser


def parse_args():
    return get_parser().parse_args()


def get_exp_dirs(
    root_dir_path,
    log_file_name: str = "err.txt",
    test_metrics_file_name: str = "test_metrics.json",
    finish_err_log: str = "`Trainer.fit` stopped: `max_epochs=",
    finished_exps: int = 0,
    tested_exps: int = 0
):
    not_finished_exp_dirs = []
    for exp_dir in os.listdir(root_dir_path):
        exp_dir = os.path.abspath(os.path.join(root_dir_path, exp_dir))
        if not os.path.isdir(exp_dir):
            continue
        
        is_exp_finished = False
        err_file_path = os.path.join(exp_dir, log_file_name)
        if os.path.exists(err_file_path):
            with open(err_file_path, "r") as fd:
                is_exp_finished = any([finish_err_log in line.strip() for line in fd])

        is_exp_tested = False
        test_metrics_file_path = os.path.join(exp_dir, test_metrics_file_name)
        if os.path.exists(test_metrics_file_path):
            is_exp_tested = True

        if is_exp_finished == finished_exps and (tested_exps not in [0, 1] or is_exp_tested == tested_exps):
            not_finished_exp_dirs.append(exp_dir)
    return not_finished_exp_dirs


def main(args):
    not_finished_exp_dirs = get_exp_dirs(
        args.root_dir_path,
        finished_exps=args.finished_exps,
        tested_exps=args.tested_exps
    )
    for exp_dir in not_finished_exp_dirs:
        print(exp_dir)


if __name__ == "__main__":
    args = parse_args()
    main(args)
