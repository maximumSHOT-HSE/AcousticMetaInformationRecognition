import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
import src.data.nessi as nessi
from omegaconf import OmegaConf
from hydra.utils import instantiate
import torch
import torch.nn as nn


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    cfg = OmegaConf.load(args.config)
    model = instantiate(cfg.model.net)
    n_params = sum(param.numel() for param in model.parameters())
    if n_params >= 1e6:
        print(f"{n_params / 1e6} M")
    elif n_params >= 1e3:
        print(f"{n_params / 1e3} K")
    else:
        print(n_params)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
