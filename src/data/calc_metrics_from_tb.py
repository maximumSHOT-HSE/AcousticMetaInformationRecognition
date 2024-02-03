import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from tbparse import SummaryReader
from collections import defaultdict


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logdir", type=str, required=True)
    parser.add_argument("--choose-best-checkpoint-metric-name", type=str, required=False, default="f1_score")
    return parser


def parse_args():
    return get_parser().parse_args()


def find_best_checkpoint(checkpoints_dir, best_step):
    best_checkpoint_path = None
    min_dist = None
    
    for f in os.listdir(checkpoints_dir):
        try:
            step = int(f.split("step=")[-1].split(".")[0])
            dist = abs(best_step - step)
            if min_dist is None or min_dist > dist:
                min_dist = dist
                best_checkpoint_path = os.path.join(checkpoints_dir, f)
        except Exception as e:
            continue

    return best_checkpoint_path


def get_ranked_list_of_checkpoints_by_metric_from_tb(logdir, metric_name, top_k):
    reader = SummaryReader(logdir)
    df = reader.scalars
    df = df[df["tag"] == metric_name]
    df = df.nlargest(n=top_k, columns="value")
    top_k_checkpoints = list(df["step"].values)
    top_k_checkpoints_paths = [
        os.path.abspath(find_best_checkpoint(os.path.join(logdir, "..", "checkpoints"), best_step=x))
        for x in top_k_checkpoints
    ]
    return top_k_checkpoints_paths


def get_meta_info_from_tb(logdir, choose_best_checkpoint_metric_name):
    reader = SummaryReader(logdir)
    df = reader.scalars

    best_step = df[df["tag"] == choose_best_checkpoint_metric_name].nlargest(n=1, columns="value").iloc[0]["step"]

    best_step_metrics = df[df["step"] == best_step]

    labels = list(sorted(set(row["tag"].split(".")[0] for row in best_step_metrics.iloc if "." in row["tag"])))
    metrics_names = list(sorted(set(row["tag"].split(".")[1] for row in best_step_metrics.iloc if "." in row["tag"])))

    metrics_data = defaultdict(list)
    metrics_data["label"] = labels + ["all"]
    for metric_name in metrics_names:
        metrics_data[metric_name] = [
            best_step_metrics[best_step_metrics["tag"] == f"{label}.{metric_name}"].iloc[0]["value"] 
            for label in labels
        ] + [best_step_metrics[best_step_metrics["tag"] == metric_name].iloc[0]["value"]]

    metrics = pd.DataFrame.from_dict(metrics_data).sort_values(by=[choose_best_checkpoint_metric_name], ascending=False)



    return {
        "best_step": best_step,
        "max_steps": df["step"].max(),
        "metrics": metrics
    }


def main(args):
    meta_info = get_meta_info_from_tb(args.logdir, args.choose_best_checkpoint_metric_name)
    print(f"found best step: {meta_info['best_step']}")
    print(f"max steps      : {meta_info['max_steps']}")
    print("Metrics")
    print(meta_info["metrics"])
    
    df = meta_info["metrics"]
    print(df[df["label"] == "all"].iloc[0]["f1_score"])


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
