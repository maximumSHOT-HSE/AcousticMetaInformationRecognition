import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from omegaconf import OmegaConf
from collections import defaultdict


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inference-configs", type=str, nargs="+", required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def build_ensemble_prediction(true_df, pred_dfs, weights, labels):
    pred_dfs = [df.sort_values(by=["filename"]) for df in pred_dfs]
    true_df = true_df.sort_values(by=["filename"])
    for i in range(len(pred_dfs)):
        assert pred_dfs[i]["filename"].tolist() == true_df["filename"].tolist()

    ensemble_pred_matrix = np.array([np.array(df[labels]) for df in pred_dfs])
    W = np.array(weights).reshape(-1, 1, 1)
    ensemble_pred_matrix = (ensemble_pred_matrix * W).sum(axis=0)
    
    pred_df = defaultdict(list)
    for i in tqdm(range(len(true_df))):
        pred_df["filename"].append(true_df.iloc[i]["filename"])
        for c_id, c in enumerate(labels):
            pred_df[c].append(ensemble_pred_matrix[i, c_id])
    pred_df = pd.DataFrame.from_dict(pred_df)
    return pred_df


def main(args):
    pred_dfs = []
    true_df = None
    labels = None
    weights = []
    for inference_config in tqdm(args.inference_configs):
        pred_df = pd.read_csv(os.path.join(os.path.dirname(inference_config), "predictions.tsv"), sep="\t")
                
        if true_df is None:
            cfg = OmegaConf.load(inference_config)
            data_cfg = OmegaConf.load(cfg.model.val_ds.datasets[0].data_config_path)
            true_df = pd.read_csv(os.path.join(os.environ["ASC_DATA_ROOT_DIR"], data_cfg.parts[0].meta), sep="\t")
            labels = data_cfg.label_ids
            
        pred_dfs.append(pred_df)
    
    weights = np.ones(len(pred_dfs)) / len(pred_dfs)
    ensemble_pred_df = build_ensemble_prediction(true_df, pred_dfs, weights, labels)
    ensemble_pred_tsv_path = os.path.join(args.save_dir, "predictions.tsv")
    os.makedirs(args.save_dir, exist_ok=True)
    ensemble_pred_df.to_csv(ensemble_pred_tsv_path, sep="\t", index=False)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
