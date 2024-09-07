import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, log_loss
from omegaconf import OmegaConf


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inference-config", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def calculate_tsv_metrics(true_df, pred_df, labels):
    pred_df = pred_df.sort_values(by=["filename"])
    true_df = true_df.sort_values(by=["filename"])
    
    assert pred_df["filename"].tolist() == true_df["filename"].tolist()
    
    def get_argmax_among_labels(x):
        max_logit = None
        max_logit_label = None
        for c in labels:
            if max_logit_label is None or max_logit < x[c]:
                max_logit = x[c]
                max_logit_label = c

        return max_logit_label
    
    pred_df["scene_label"] = pred_df.apply(get_argmax_among_labels, axis=1)
    
    return {
        "accuracy_score": accuracy_score(y_true=true_df["scene_label"], y_pred=pred_df["scene_label"]),
        "f1_score": f1_score(y_true=true_df["scene_label"], y_pred=pred_df["scene_label"], average="macro"),
        "precision_score": precision_score(y_true=true_df["scene_label"], y_pred=pred_df["scene_label"], average="macro"),
        "recall_score": recall_score(y_true=true_df["scene_label"], y_pred=pred_df["scene_label"], average="macro"),
    }


def main(args):
    cfg = OmegaConf.load(args.inference_config)
    pred_df = pd.read_csv(os.path.join(os.path.dirname(args.inference_config), "predictions.tsv"), sep="\t")
    data_cfg = OmegaConf.load(cfg.model.val_ds.datasets[0].data_config_path)
    true_df = pd.read_csv(os.path.join(os.environ["ASC_DATA_ROOT_DIR"], data_cfg.parts[0].meta), sep="\t")
    
    metrics = calculate_tsv_metrics(true_df, pred_df, data_cfg.label_ids)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
