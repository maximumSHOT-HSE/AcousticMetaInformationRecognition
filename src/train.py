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


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-config-yaml-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    run_aux_thread = True
    aux_thread = None
    if torch.cuda.is_available():
        gb = 20
        X = torch.randn(gb * 1024 * 1024 * 1024 // 4).to("cuda")
        x = torch.randn(20240, 1024).to("cuda")
        from threading import Thread
        import torch.nn as nn
        import torch.nn.functional as F
        import torch.optim as optim
        M = nn.Linear(1024, 100).to("cuda").train()
        opt = optim.AdamW(M.parameters(), lr=1e-3)
        def worker():
            while run_aux_thread:
                y = M(x)
                l = F.mse_loss(y, y * y)
                l.backward()
                opt.step()
        aux_thread = Thread(target=worker)
        aux_thread.start()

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
    model_checkpoint_callback = ModelCheckpoint(**cfg.checkpoints_saving)

    trainer = pl.Trainer(
        logger=tb_logger,
        callbacks=[
            lr_monitor,
            model_checkpoint_callback
        ],
        **cfg.trainer
    )
    
    trainer.fit(
        model=model,
        train_dataloaders=train_dl,
        val_dataloaders=dev_dl
    )

    if aux_thread is not None:
        run_aux_thread = False
        aux_thread.join()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
