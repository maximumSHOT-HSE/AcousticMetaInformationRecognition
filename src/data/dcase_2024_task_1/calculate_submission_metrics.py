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
    parser.add_argument("--submission-dir", type=str, required=True)
    parser.add_argument("--reference-tsv-path", type=str, required=True)
    parser.add_argument("--meta-yaml-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def calculate_metrics(predictions_tsv_path, reference_tsv_path, filter_fn):
    pred_df = pd.read_csv(predictions_tsv_path, sep="\t")
    ref_df = pd.read_csv(reference_tsv_path, sep="\t")
    
    # filename_to_label = {row["filename"]: row["scene_label"] for row in ref_df.iloc}
    
    y_pred, y_pred_prob, y_true = [], [], []
    
    labels = pred_df.columns[1:]
    
    for pred_row, ref_row in tqdm(zip(pred_df.iloc, ref_df.iloc)):
        assert pred_row["filename"] == ref_row["filename"]
        if filter_fn(ref_row):
            max_prob_label = None
            sum_probs = 0
            for label in labels:
                sum_probs += pred_row[label]
                if max_prob_label is None or pred_row[label] > pred_row[max_prob_label]:
                    max_prob_label = label
            assert abs(sum_probs - 1) < 1e-3, sum_probs
            y_pred.append(max_prob_label)
            y_pred_prob.append([pred_row[label] for label in labels])
            y_true.append(ref_row["scene_label"])
    
    print(set(y_true))
    print(set(y_pred))
    print("total samples =", len(y_pred))

    return round(float(accuracy_score(y_true=y_true, y_pred=y_pred)) * 100, 2), round(float(log_loss(y_true=y_true, y_pred=y_pred_prob, labels=labels)), 4), labels


def main(args):
    
    cfg = OmegaConf.load(args.meta_yaml_path)
    
    for f in os.listdir(args.submission_dir):
        if not f.endswith(".csv"):
            continue
        split_value = int(f.split(".")[-2][len("split_"):])
        print("=" * 200)
        print(f)
        print(f"Split value: {split_value}")
        
        _, _, labels = calculate_metrics(os.path.join(args.submission_dir, f), args.reference_tsv_path, lambda ref_row: True)
        
        # ==== class_wise 
        print("class_wise")
        label_accuracies, label_log_losses = [], []
        for label in labels:
            label_accuracy, label_log_loss, _ = calculate_metrics(
                os.path.join(args.submission_dir, f), args.reference_tsv_path, 
                lambda ref_row: ref_row["scene_label"] == label
            )
            print(f"\t{label} -> {label_accuracy} | {label_log_loss}")
            label_accuracies.append(label_accuracy)
            label_log_losses.append(label_log_loss)
            
            cfg.results.development_dataset[f"split_{split_value}"].class_wise[label]["logloss"] = label_log_loss
            cfg.results.development_dataset[f"split_{split_value}"].class_wise[label]["accuracy"] = label_accuracy
        
        print(f"\noverall: {np.mean(label_accuracies)} | {np.mean(label_log_losses)}")
        
        cfg.results.development_dataset[f"split_{split_value}"].overall["logloss"] = round(float(np.mean(label_log_losses)), 4)
        cfg.results.development_dataset[f"split_{split_value}"].overall["accuracy"] = round(float(np.mean(label_accuracies)), 2)
        
        # ==== device_wise     
        print("class_wise")
        for device in ["a", "b", "c", "s1", "s2", "s3", "s4", "s5", "s6"]:
            device_accuracy, device_log_loss, _ = calculate_metrics(
                os.path.join(args.submission_dir, f), args.reference_tsv_path, 
                lambda ref_row: os.path.splitext(ref_row["filename"])[0].split("-")[-1] == device
            )
            print(f"\t{device} -> {device_accuracy} | {device_log_loss}")
            
            cfg.results.development_dataset[f"split_{split_value}"].device_wise[device]["logloss"] = device_log_loss
            cfg.results.development_dataset[f"split_{split_value}"].device_wise[device]["accuracy"] = device_accuracy

    OmegaConf.save(cfg, os.path.splitext(args.meta_yaml_path)[0] + ".with_metrics.yaml")


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
