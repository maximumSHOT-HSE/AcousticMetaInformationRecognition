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
    parser.add_argument("--inference-config-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    inference_dir = os.path.dirname(args.inference_config_path)

    cfg = OmegaConf.load(args.inference_config_path)
    
    cfg.model["exp_dir"] = inference_dir
    model = load_class_by_config(cfg.model)
    # model = model.half()

    trainer = pl.Trainer(**cfg.trainer)
    predictions = trainer.predict(
        model=model,
        dataloaders=model.val_dataloader()
    )

    model.post_process_predictions(predictions=predictions, inference_dir=inference_dir)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
