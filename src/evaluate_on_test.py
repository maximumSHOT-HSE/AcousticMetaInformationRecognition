import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from omegaconf import OmegaConf
from src.utils import load_class_by_config
from torch.utils.data import DataLoader
import pytorch_lightning as pl
import torch
from src.data.calc_metrics_from_tb import get_meta_info_from_tb, find_best_checkpoint
import pickle
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    cfg = OmegaConf.load(os.path.join(args.exp_dir_path, "train_config.yaml"))
    model = load_class_by_config(cfg.model)
    meta_info = get_meta_info_from_tb(logdir=os.path.join(args.exp_dir_path, "logs"), 
                                      choose_best_checkpoint_metric_name="f1_score")
    best_checkpoint_path = find_best_checkpoint(os.path.join(args.exp_dir_path, "checkpoints"), 
                                                best_step=meta_info["best_step"])
    model.load_state_dict(torch.load(best_checkpoint_path, map_location="cpu")["state_dict"])
    
    print(f"found best_step = {meta_info['best_step']}")
    print(f"found best_checkpoint_path = {best_checkpoint_path}")
    print(model)

    cfg.data.datasets["test_dataset"] = cfg.data.datasets["train_dataset"]
    cfg.data.datasets["test_dataset"].folds += cfg.data.datasets["dev_dataset"].folds
    cfg.data.datasets["test_dataset"]["use_folds"] = False
    
    test_ds = load_class_by_config(cfg.data.datasets.test_dataset)
    
    test_dl = DataLoader(
        dataset=test_ds,
        **cfg.data.dataloaders.dev_dataloader
    )

    trainer = pl.Trainer(**cfg.trainer)

    test_predictions = torch.cat(trainer.predict(model, dataloaders=test_dl)).numpy()
    np.save(
        os.path.join(args.exp_dir_path, "test_predictions.npy"),
        test_predictions
    )
    
    labels = test_ds.labels.numpy()
    np.save(
        os.path.join(args.exp_dir_path, "test_labels.npy"),
        labels
    )
    
    test_predictions_labels = test_predictions.argmax(axis=1)

    test_metrics = {
        "accuracy_score": accuracy_score(y_true=labels, y_pred=test_predictions_labels),
        "f1_score": f1_score(y_true=labels, y_pred=test_predictions_labels, average="macro"),
        "precision_score": precision_score(y_true=labels, y_pred=test_predictions_labels, average="macro"),
        "recall_score": recall_score(y_true=labels, y_pred=test_predictions_labels, average="macro")
    }
    with open(os.path.join(args.exp_dir_path, "test_metrics.json"), "w") as fd:
        json.dump(test_metrics, fd)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
