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
from pytorch_lightning.callbacks import LearningRateMonitor
import pytorch_lightning as pl


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-config-yaml-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    cfg = OmegaConf.load(args.train_config_yaml_path)

    tb_logger = TensorBoardLogger(
        save_dir=os.path.join(os.path.dirname(args.train_config_yaml_path), "logs", cfg.logger.exp_name),
        name=cfg.logger.exp_name
    )

    model = load_class_by_config(cfg.model)

    train_ds = load_class_by_config(cfg.data.datasets.train_dataset)
    dev_ds = load_class_by_config(cfg.data.datasets.dev_dataset)
    
    train_dl = DataLoader(
        dataset=train_ds,
        **cfg.data.dataloaders.train_dataloader
    )
    
    dev_dl = DataLoader(
        dataset=dev_ds,
        **cfg.data.dataloaders.dev_dataloader
    )
    
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    
    trainer = pl.Trainer(
        logger=tb_logger,
        callbacks=[lr_monitor],
        **cfg.trainer
    )
    
    trainer.fit(
        model=model,
        train_dataloaders=train_dl,
        val_dataloaders=dev_dl
    )


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
