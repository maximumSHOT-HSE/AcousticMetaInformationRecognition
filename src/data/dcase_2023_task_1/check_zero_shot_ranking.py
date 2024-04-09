import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from collections import Counter
from typing import List, Tuple
from pathlib import Path
from omegaconf import OmegaConf
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt


"""
Checking whether it is possible to estimate relative rankings
of labels subset using prediction of full model which was
trained on all labels

1. Take all-labels-trained model
2. For each of the test sample fix the ranking of labels accrording to the predicted probabilities
3. Fix labels subset
4. For each sample take the label from the fixed labels subset with the best rank
5. Calculate f1_score
6. Calculate subset-labels-trained model
7. Compare ranking of the subsets
"""


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", type=str, required=True)
    parser.add_argument("--save-fig-path-prefix", type=str, required=True)
    parser.add_argument("--labels-subset-size", type=int, required=False, default=None)
    return parser


def parse_args():
    return get_parser().parse_args()


def get_tested_labels_subsets_info(src_dir) -> List[Tuple[np.ndarray, np.ndarray]]:
    mask_to_metrics = {}
    for path in Path(src_dir).rglob("*/test_metrics.json"):
        mask = path.parent.name[-10:]
        with open(path, "r") as fd:
            metrics = json.load(fd)
        mask_to_metrics[mask] = metrics
    return mask_to_metrics


def generate_pseudo_metrics(y_true, logits):
    mask_to_pseudo_metrics = {}
    n_labels = logits.shape[-1]
    max_abs_value = np.abs(logits).max() + 123
    for mask in tqdm(range(2 ** n_labels), total=2 ** n_labels):
        labels_in_mask = [i for i in range(n_labels) if (1 << i) & mask]
        if len(labels_in_mask) < 2:
            continue
        samples_mask = np.isin(y_true, labels_in_mask)
        mask_y_true = y_true[samples_mask]
        mask_logits = logits[samples_mask]
        labels_mask = np.repeat(np.isin(np.arange(n_labels), labels_in_mask).reshape(1, -1), len(mask_logits), axis=0)
        mask_logits[~labels_mask] = -max_abs_value
        mask_pred = mask_logits.argmax(axis=1)
        pseudo_metrics = {
            "accuracy_score": accuracy_score(y_true=mask_y_true, y_pred=mask_pred),
            "f1_score": accuracy_score(y_true=mask_y_true, y_pred=mask_pred),
            "precision_score": accuracy_score(y_true=mask_y_true, y_pred=mask_pred),
            "recall_score": accuracy_score(y_true=mask_y_true, y_pred=mask_pred)
        }
        mask_name = "".join(str(int(i in labels_in_mask)) for i in range(n_labels))
        mask_to_pseudo_metrics[mask_name] = pseudo_metrics
    return mask_to_pseudo_metrics   
    

def main(args):
    all_labels = OmegaConf.load(Path(args.exp_dir) / "n_labels_10" / "exp_1111111111" / "train_config.yaml").label_ids
    
    all_ref_labels = np.load(os.path.join(args.exp_dir, "n_labels_10", "exp_1111111111", "test_labels.npy"))
    all_ref_logits = np.load(os.path.join(args.exp_dir, "n_labels_10", "exp_1111111111", "test_predictions.npy"))
    
    mask_to_real_metrics = get_tested_labels_subsets_info(args.exp_dir)
    mask_to_pseudo_metrics = generate_pseudo_metrics(y_true=all_ref_labels, logits=all_ref_logits)
    
    metrics_names = list(next(iter(mask_to_pseudo_metrics.values())).keys())
    masks = list(set(mask_to_real_metrics.keys()) & set(mask_to_pseudo_metrics.keys()))

    if args.labels_subset_size is not None:
        masks = [mask for mask in masks if sum(int(c == '1') for c in mask) == args.labels_subset_size]

    print(f"Number of masks = {len(masks)}")
    
    for metric_name in metrics_names:
        plt.cla()
        plt.clf()
        plt.figure(figsize=(10, 10))
        plt.title(metric_name)
        plt.scatter(
            [mask_to_real_metrics[mask]["f1_score"] for mask in masks], 
            [mask_to_pseudo_metrics[mask]["f1_score"] for mask in masks]
        )
        plt.xlabel("real")
        plt.ylabel("pseudo")
        plt.tight_layout()
        plt.savefig(f"{args.save_fig_path_prefix}.{metric_name}.png")


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
