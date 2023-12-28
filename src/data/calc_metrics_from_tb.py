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


def main(args):
    reader = SummaryReader(args.logdir)
    df = reader.scalars

    best_step = df[df["tag"] == args.choose_best_checkpoint_metric_name].nlargest(n=1, columns="value").iloc[0]["step"]

    print(f"found best step: {best_step}")
    print(f"max steps      : {df['step'].max()}")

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
    
    metrics = pd.DataFrame.from_dict(metrics_data).sort_values(by=[args.choose_best_checkpoint_metric_name], ascending=False)
    print(metrics)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
