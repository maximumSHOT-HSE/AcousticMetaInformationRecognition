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
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
import pytorch_lightning as pl
import torch
import shutil
import sed_scores_eval
from scipy.ndimage import median_filter


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inference-config-yaml-path", type=str, required=True)
    parser.add_argument("--ckpt-path", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = OmegaConf.load(args.inference_config_yaml_path)
    shutil.copy(args.inference_config_yaml_path, os.path.join(args.out_dir, "inference_config.yaml"))
    
    model = load_class_by_config(cfg.model)

    trainer = pl.Trainer(**cfg.trainer)
    predictions = trainer.predict(
        model=model,
        dataloaders=model.val_dataloader(),
        ckpt_path=args.ckpt_path
    )

    # print(model.val_dataloader().dataset.datasets[-1].filenames)

    # x = predictions[0]
    # print(x)
    # torch.save(x, "pred.pt")
    # exit(0)

    # predictions = [torch.load("pred.pt")]
    predictions = [
        np.transpose(pred_strong[:, :T].numpy(), (1, 0))  # [T, n_labels]
        for batch_preds_strong, lens in predictions 
        for pred_strong, T in zip(batch_preds_strong, lens)
    ]
    
    meta_infos = [
        (ds.get_meta_info(i), part_name)
        for part_name, ds in zip(model.val_datasets_part_names, model.val_dataloader().dataset.datasets)
        for i in range(len(ds))
    ]

    scores_dir = os.path.join(args.out_dir, "scores")
    os.makedirs(scores_dir, exist_ok=True)
    for part_name in model.val_datasets_part_names:
        for median_filter_size in cfg.model.postprocessing.median_filter.sizes:
            part_scores_dir = os.path.join(scores_dir, part_name, f"median_filter_{median_filter_size}")
            os.makedirs(part_scores_dir, exist_ok=True)

    labels = model.val_dataloader().dataset.datasets[0].labels

    for median_filter_size in cfg.model.postprocessing.median_filter.sizes:
        for arr, (rows, part_name) in tqdm(zip(predictions, meta_infos), total=len(predictions), desc="saving scores"):
            arr = median_filter(arr, size=(median_filter_size, 1))
            part_scores_dir = os.path.join(scores_dir, part_name, f"median_filter_{median_filter_size}")
            T = arr.shape[0]
            duration = rows[0]["duration"]
            filename = rows[0]["filename"]
            sed_scores_eval.io.write_sed_scores(
                arr,
                os.path.splitext(os.path.join(part_scores_dir, filename))[0] + ".tsv",
                timestamps=np.arange(T + 1) * duration / T,
                event_classes=labels
            )


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
