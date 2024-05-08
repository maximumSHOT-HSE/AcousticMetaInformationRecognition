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
from src.utils import override_config


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-config-yaml-path", type=str, required=True)
    parser.add_argument("--exp-dir", type=str, required=True)
    parser.add_argument("--override", type=str, action="append", nargs="+")
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    cfg = OmegaConf.load(args.train_config_yaml_path)

    if args.override:
        cfg = override_config(cfg, dict([tuple(s[0].split("=")) for s in args.override]))

    os.makedirs(args.exp_dir, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(args.exp_dir, "train_config.yaml"))

    log_dir = os.path.join(args.exp_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    tb_logger = TensorBoardLogger(save_dir=log_dir, name=cfg.logger.exp_name)

    model = load_class_by_config(cfg.model)

    lr_monitor = LearningRateMonitor()
    model_checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(args.exp_dir, "checkpoints"),
        **cfg.checkpoints_saving
    )

    trainer = pl.Trainer(
        logger=tb_logger,
        callbacks=[
            lr_monitor,
            model_checkpoint_callback
        ],
        **cfg.trainer
    )

    trainer.fit(model=model)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
