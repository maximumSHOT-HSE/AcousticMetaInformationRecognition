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


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-config-yaml-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    cfg = OmegaConf.load(args.train_config_yaml_path)

    model = load_class_by_config(cfg.model)

    print(model)

    # train_ds = load_class_by_config(cfg.data.datasets.train_dataset)
    dev_ds = load_class_by_config(cfg.data.datasets.dev_dataset)
    
    # print(len(train_ds))
    print(len(dev_ds))
    
    dev_dl = DataLoader(
        dataset=dev_ds,
        **cfg.data.dataloaders.dev_dataloader
    )
    
    for x in dev_dl:
        spec = x[0]
        out = model(spec)
        print(out.shape)
        break


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
