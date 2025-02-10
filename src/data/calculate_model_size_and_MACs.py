import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
import src.data.nessi as nessi
from omegaconf import OmegaConf
from src.utils import load_class_by_args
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
    model = load_class_by_args(cfg.model.net)
    print(model)
    # model.task_specific = nn.ModuleList([model.task_specific[0]])
    # print(model)
    # x = torch.randn((1, 1, 101, 128))
    # out = model.common(x=x)
    # print(out["x"].shape)  # [1, 64, 25, 32]   [1, C, 25, 1]
    # exit(0)
    print("=" * 200)
    nessi.get_model_size(model.common, "torch", (1, 1, 101, 128))
    print("=" * 200)
    nessi.get_model_size(model.task_specific[0], "torch", (1, 512, 25, 1))
    print("=" * 200)
    nessi.get_model_size(model.task_specific[1], "torch", (1, 512, 25, 1))
    print("=" * 200)
    nessi.get_model_size(model.task_specific[2], "torch", (1, 512, 25, 1))
    print("=" * 200)

    # net = model.task_specific[0].speech_separation_model
    # nessi.get_model_size(net, "torch", (1, 1, 16000))

    # net = model.task_specific[0].speaker_diarization_model
    # print(net)

    # print(sum(p.numel() for p in net.parameters()) / 1e6)
    
    """
    32 64 | 128 | 256 256 | 512 512
    
    tiny:
        encoder: size = 19.01K   | MAC = 63.32M
        asc:     size = 4.81K    | MAC = 4.81K
        sed:     size = 126.99K  | MAC = 3.11M
        diar2:   size = 199.75K  | MAC = 2.80M

    small:
        encoder: size = 93.12K   | MAC = 122.41M
        asc:     size = 17.81K   | MAC = 17.81K
        sed:     size = 499.73K  | MAC = 12.37M
        diar2:   size = 792.71K  | MAC = 11.10M

    medium:
        encoder: size = 979.39K  | MAC = 358.49M
        asc:     size = 68.36K   | MAC = 68.36K
        sed:     size = 1.98M    | MAC = 49.32M
        diar2:   size = 3.16M    | MAC = 44.21M
        
        MAC_max = 358.49M + 49.32M = 407.81

        custom:
            MAC_max = max(358.49M + 68.36K, 122.41M + 12.37M) = 358.56M (-12.07%)

    large:
        encoder: size = 4.52M  | MAC = 594.5M
        asc:     size = 267.78K  | MAC = 267.78K
        sed:     size = 7.90M  | MAC = 196.94M
        diar2:   size = 12.61M  | MAC = 176.5M

        MAC_sum = 594.5M + 267.78K + 196.94M + 176.5M = 968.21M
        MAC_max = 594.5M + 196.94M = 791.44M

        custom:
            MAC_max = max(594.5M + 267.78K, 358.49M + 49.32M) = max(594.76M, 407.81M) = 594.76M (-24.85%)
    """


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
