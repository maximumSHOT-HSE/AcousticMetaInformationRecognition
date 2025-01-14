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
    parser.add_argument("--train-config-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    cfg = OmegaConf.load(args.train_config_path)
    model = load_class_by_args(cfg.model.net)
    # model.task_specific = nn.ModuleList([model.task_specific[0]])
    # print(model)
    # nessi.get_model_size(model, "torch", (1, 1, 101, 128))
    
    net = model.task_specific[0].speech_separation_model
    # nessi.get_model_size(net, "torch", (1, 1, 16000))

    # net = model.task_specific[0].speaker_diarization_model
    # print(net)

    print(sum(p.numel() for p in net.parameters()) / 1e6)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
