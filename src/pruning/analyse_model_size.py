import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from omegaconf import OmegaConf
from hydra.utils import instantiate
from src.utils import load_state_dict
import torch


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    W = torch.load(args.ckpt_path, map_location["cpu"])["state_dict"]
    print(W.keys())


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
    print("OK")
