import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)
from collections import defaultdict


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-labels-exp-dir", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def get_labelwise_metrics(y_true, y_pred):
    metrics_dict = {}
    for label in range(10):
        y_true_label = (y_true == label).astype(int)
        y_pred_label = (y_pred == label).astype(int)
        metrics_dict[label] = f1_score(y_true=y_true_label, y_pred=y_pred_label)
    return metrics_dict


def read_test_metrics(exp_dir_path):
    test_metrics_filepath = os.path.join(exp_dir_path, "test_metrics.json")
    if not os.path.exists(test_metrics_filepath):
        return {}
    with open(test_metrics_filepath, "r") as fd:
        return json.load(fd)


def main(args):
    predictions_filepath = os.path.join(args.all_labels_exp_dir, "test_predictions.npy")
    labels_filepath = os.path.join(args.all_labels_exp_dir, "test_labels.npy")
    
    test_predictions = np.load(predictions_filepath).argmax(axis=1)
    labels = np.load(labels_filepath)
    
    labelwise_metrics = get_labelwise_metrics(y_true=labels, y_pred=test_predictions)
    
    for t in ["low", "high"]:
        # print(t)
        seq = []
        cur = [0 for _ in range(10)]
        for k, v in sorted(labelwise_metrics.items(), key=lambda x: x[1], reverse=t == "high"):
            cur[k] = 1
            seq.append(f"exp_{''.join(map(str, cur))}")

        for exp_name in seq:
            n_labels = sum(int(c == "1") for c in exp_name)
            exp_dir = os.path.join(os.path.dirname(args.all_labels_exp_dir), exp_name).replace("n_labels_10", f"n_labels_{str(n_labels).zfill(2)}")
            print(f"n_labels_{str(n_labels).zfill(2)}/{exp_name}", n_labels, read_test_metrics(exp_dir))
            # print(f"n_labels_{str(n_labels).zfill(2)}/{exp_dir}")


if __name__ == "__main__":
    args = parse_args()
    # print(json.dumps(vars(args), indent=2))
    main(args)
