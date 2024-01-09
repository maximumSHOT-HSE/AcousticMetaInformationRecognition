import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from omegaconf import OmegaConf
from copy import deepcopy
from tqdm import tqdm


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-train-config", type=str, required=True)
    parser.add_argument("--tgt-root-dir-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    cfg = OmegaConf.load(args.base_train_config)
    
    all_labels = cfg.label_ids
    n = len(all_labels)
    print(n)
    
    for n_labels in range(2, n + 1):
        os.makedirs(os.path.join(args.tgt_root_dir_path, f"n_labels_{str(n_labels).zfill(2)}"), 
                    exist_ok=True)

    for mask in tqdm(range(2 ** n)):
        mask_ar = [0 for _ in range(n)]
        mask_ids = []
        for i in range(n):
            if (2 ** i) & mask:
                mask_ar[i] = 1
                mask_ids.append(i)
        if len(mask_ids) < 2:
            continue
        mask_desc = "".join(map(str, mask_ar))
        mask_dir = os.path.join(args.tgt_root_dir_path, 
                                f"n_labels_{str(len(mask_ids)).zfill(2)}",
                                f"exp_{mask_desc}")
        os.makedirs(mask_dir, exist_ok=True)
        
        mask_cfg = deepcopy(cfg)

        mask_label_ids = [all_labels[i] for i in mask_ids]
        mask_cfg.label_ids = mask_label_ids
        mask_cfg.model.label_ids = mask_label_ids
        mask_cfg.data.datasets.train_dataset.label_ids = mask_label_ids
        mask_cfg.data.datasets.dev_dataset.label_ids = mask_label_ids

        mask_cfg.checkpoints_saving.dirpath = os.path.abspath(os.path.join(mask_dir, "checkpoints"))

        OmegaConf.save(config=mask_cfg, f=os.path.join(mask_dir, "train_config.yaml"))


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
