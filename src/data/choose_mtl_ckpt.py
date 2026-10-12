import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from tbparse import SummaryReader


TARGET_METRICS = {
    "vad": ("roc_auc_score.ai_shell_4", 0.933, "max"),
    "gender": ("tot_accuracy_score", 0.962, "max"),
    "age": ("tot_accuracy_score", 0.672, "max"),
    "diar": ("DER.libri2mix", 0.134, "min"),
    "cmd": ("tot_accuracy_score", 0.945, "max"),
    "sed": ("f_measure.devtest", 0.633, "max"),
    "asc": ("tot_f1_score", 0.493, "max")
}

def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", type=str, required=True)
    parser.add_argument("--tasks", type=str, nargs="+", required=True)
    return parser


def find_mtl_ckpt(exp_dir, tasks):
    print(tasks)
    tags = [f"val/ds_id_{i}.{TARGET_METRICS[t][0]}" for i, t in enumerate(tasks)]
    target_metric_values = [TARGET_METRICS[t][1] for t in tasks]
    print(tags)
    print(target_metric_values)
    logs_dir = os.path.join(exp_dir, "logs")
    reader = SummaryReader(logs_dir)
    scalars_df = reader.scalars
    best_step = None
    best_step_min_rel = None
    for step, step_df in scalars_df.groupby("step"):
        tag_to_value = {row["tag"]: row["value"] for row in step_df.iloc}
        try:
            step_metric_values = [tag_to_value[tag] for tag in tags]
        except:
            continue
        rel = [sv / tv - 1 for sv, tv in zip(step_metric_values, target_metric_values)]
        rel = [(x if TARGET_METRICS[t][2] == "max" else -x) for x, t in zip(rel, tasks)]
        min_rel = min(rel)
        if best_step_min_rel is None or best_step_min_rel < min_rel:
            best_step_min_rel = min_rel
            best_step = step
            
    scalars_df = scalars_df[scalars_df.step == best_step]
    tag_to_value = {row["tag"]: row["value"] for row in scalars_df.iloc}
    
    print(f"best_step_min_rel = {best_step_min_rel}")
    print(f"best_step = {best_step}")
    for task, tag in zip(tasks, tags):
        print(task, "\t", round(tag_to_value[tag] * 100, 1), "\t", round((1 - tag_to_value[tag]) * 100, 1))


def parse_args():
    return get_parser().parse_args()


def main(args):
    find_mtl_ckpt(args.exp_dir, args.tasks)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
