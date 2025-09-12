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


def show_n_params(n_params):
    if n_params >= 1e6:
        print(f"{n_params / 1e6} M")
    elif n_params >= 1e3:
        print(f"{n_params / 1e3} K")
    else:
        print(n_params)


def main(args):
    cfg = OmegaConf.load(args.config)
    model = instantiate(cfg.model.net)
    n_params = sum(param.numel() for param in model.parameters())
    print("n_params")
    show_n_params(n_params)
    n_common_params = sum(param.numel() for param in model.common.parameters())
    print("n_common_params")
    show_n_params(n_common_params)

    print(f"share = {n_common_params} ({round(100 * n_common_params / n_params, 2)})")


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
