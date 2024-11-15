import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from pathlib import Path
from omegaconf import OmegaConf
from copy import deepcopy
import sys


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    checkpoints_dir = os.path.join(args.exp_dir, "checkpoints")
    inference_cfg = OmegaConf.load(os.path.join(args.exp_dir, "inference_config.yaml"))
    for ckpt_path in Path(checkpoints_dir).rglob("*.ckpt"):
        rel_path = os.path.relpath(str(ckpt_path), checkpoints_dir)
        save_inf_dir = os.path.join(args.exp_dir, "inference", rel_path)
        os.makedirs(save_inf_dir, exist_ok=True)
        ckpt_inf_config = deepcopy(inference_cfg)
        ckpt_inf_config["model"]["init_net"] = os.path.abspath(str(ckpt_path))
        save_cfg_path = os.path.join(save_inf_dir, "config.yaml")
        OmegaConf.save(ckpt_inf_config, save_cfg_path)
        print(save_cfg_path)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2), file=sys.stderr)
    main(args)
