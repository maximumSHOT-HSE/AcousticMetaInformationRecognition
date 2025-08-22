import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from omegaconf import OmegaConf
from hydra.utils import instantiate
import pickle
import matplotlib.pyplot as plt


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    cfg = OmegaConf.load(args.config)
    print(cfg)
    cfg.model.train_dl.dataset.datasets[0].data_config_path = cfg.model.val_dl.dataset.datasets[0].data_config_path
    model = instantiate(cfg.model)

    for batch_idx, batch in enumerate(model.val_dataloader()):
        model.validation_step(batch, batch_idx)
        break
    
    debug_dir = "debug_dir"
    os.makedirs(debug_dir, exist_ok=True)
    
    x = model.val_steps_buffers[0][0]
    for filename, strong_pred, labels in tqdm(zip(x["filename"], x["strong_pred"], x["labels"])):
        save_path = os.path.join(debug_dir, f"{os.path.basename(filename)}.png")
        plt.cla()
        plt.clf()
        # plt.plot(labels.float().tolist())
        print(strong_pred.shape)
        plt.plot(strong_pred.numpy().reshape(-1))
        plt.tight_layout()
        plt.savefig(save_path)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
