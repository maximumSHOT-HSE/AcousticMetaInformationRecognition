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
from collections import Counter


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-path", type=str, required=True)
    parser.add_argument("--n-tasks", type=int, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    W = torch.load(args.ckpt_path, map_location="cpu")["state_dict"]
    total_n_params = 0
    total_n_masks = Counter()
    total_active_params = 0
    total_shared_params = 0
    total_params_to_infer = 0
    for k, v in W.items():
        if "running" in k:
            continue
        if "_mask_" not in k:
            total_n_params += v.numel()
            if k.endswith("_orig"):
                masks = torch.stack([W.get(k[:-len("_orig")] + f"_mask_{i}", torch.zeros_like(v)) for i in range(args.n_tasks)])
                mask_or = masks.max(dim=0).values
                total_active_params += mask_or.sum().item()
                mask_and = masks.min(dim=0).values
                if "common" in k:
                    total_shared_params += mask_and.sum().item()
                total_params_to_infer += masks.sum().item()
            else:
                total_active_params += v.numel()
                if "common" in k:
                    total_shared_params += v.numel()
                total_params_to_infer += v.numel() * args.n_tasks
        else:
            task_id = int(k[-1])
            total_n_masks[task_id] += v.sum().item()
        
    print(f"total_n_params = {total_n_params}")
    print(f"total_n_masks = {total_n_masks}")
    print(f"total_active_params = {total_active_params} ({round(100 * total_active_params / total_n_params, 2)})")
    print(f"total_shared_params = {total_shared_params} ({round(100 * total_shared_params / total_active_params, 2)})")
    print(f"total_params_to_infer = {total_params_to_infer} ({round(100 * total_params_to_infer / total_n_params, 2)})")


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
