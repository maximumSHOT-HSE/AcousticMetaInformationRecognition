import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from src.data.get_not_finished_exps import get_exp_dirs
from src.data.calc_metrics_from_tb import get_meta_info_from_tb
import seaborn as sns
import matplotlib.pyplot as plt
sns.set_theme(style="whitegrid")
from collections import defaultdict


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exps-root-dir-path", type=str, required=True)
    parser.add_argument("--report-dir-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    data_dict = defaultdict(list)
    for n_labels in range(2, 11):
        subroot_dir_path = os.path.join(args.exps_root_dir_path, f"n_labels_{str(n_labels).zfill(2)}")
        finished_exp_dirs = get_exp_dirs(subroot_dir_path, finished_exps=True)
        print(f"{subroot_dir_path} = {len(finished_exp_dirs)}")
        for finished_exp_dir in finished_exp_dirs:
            meta_info = get_meta_info_from_tb(os.path.join(finished_exp_dir, "logs"), "f1_score")
            metrics_df = meta_info["metrics"]
            
            all_metrics_row_df = metrics_df[metrics_df["label"] == "all"]
            
            data_dict["n_labels"].append(n_labels)
            data_dict["f1_score"].append(all_metrics_row_df.iloc[0]["f1_score"])
            data_dict["model"].append("cp_mobile")

    df = pd.DataFrame.from_dict(data_dict)
    
    sns.boxplot(data=df, x="n_labels", y="f1_score", hue="model")
    plt.tight_layout()
    plt.savefig(os.path.join(args.report_dir_path, "f1_score_distr.png"))


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
