import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from omegaconf import OmegaConf
from src.utils import load_class_by_args


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    cfg = OmegaConf.load(args.config_path)
    model = load_class_by_args(cfg.model.net)
    model.describe_size()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
