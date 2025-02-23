import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from omegaconf import OmegaConf
from src.utils import load_class_by_config
import torch
import matplotlib.pyplot as plt
import itertools


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def plot_pseudo_mean(model):
    
    pseudo_labels = []
    
    for batch in tqdm(model.train_dataloader()):
    #     real_label = torch.stack(batch["real_label"])
        pseudo_label = torch.stack(batch["label"])
        print(pseudo_label.mean(), flush=True)
        pseudo_labels.append(pseudo_label)

    #     real_labels.append(real_label.mean(dim=2))
    #     pseudo_labels.append(label.mean(dim=2))

    # torch.save(real_labels, "unlabel.real.ckpt")
    torch.save(pseudo_labels, "pseudo.sed_0_9.ckpt")



def plot_pseudo_hist(model):
    
    # real_labels = []
    # pseudo_labels = []
    
    # for batch in tqdm(model.train_dataloader()):
    #     real_label = torch.stack(batch["real_label"])
    #     label = torch.stack(batch["label"])
        
    #     real_labels.append(real_label.mean(dim=2))
    #     pseudo_labels.append(label.mean(dim=2))

    # torch.save(real_labels, "unlabel.real.ckpt")
    # torch.save(pseudo_labels, "synth.pseudo.ckpt")

    labels = [
        "Alarm_bell_ringing",
        "Blender",
        "Cat",
        "Dishes",
        "Dog",
        "Electric_shaver_toothbrush",
        "Frying",
        "Running_water",
        "Speech",
        "Vacuum_cleaner",
    ]

    for part in ["strong", "val"]:
        real_labels = torch.load(f"{part}.real.ckpt")
        pseudo_labels = torch.load(f"{part}.pseudo.ckpt")
        for i, l in enumerate(labels):
            plt.cla()
            plt.clf()
            plt.figure(figsize=(10, 10))
            plt.xlabel("real")
            plt.ylabel("strong")
            plt.title(f"{part}.{l}")

            xs = []
            for batch in real_labels:
                xs += batch[:, i].tolist()
            ys = []
            for batch in pseudo_labels:
                ys += batch[:, i].tolist()
            print(i, l, len(xs), len(ys))
            plt.scatter(x=xs, y=ys, label=l)
            plt.tight_layout()
            plt.legend()
            plt.savefig(f"{part}.{l}.png")

    for part in ["unlabel", "weak", "synth"]:
        for i, l in enumerate(labels):
            plt.cla()
            plt.clf()
            plt.figure(figsize=(10, 10))
            plt.title(f"{part}.{l}")
            ys = []
            for batch in pseudo_labels:
                ys += batch[:, i].tolist()
            plt.hist(ys, label=l)
            plt.tight_layout()
            plt.legend()
            plt.savefig(f"{part}.{l}.png")


def plot_prediction_example(model):
    
    labels = [
        "Alarm_bell_ringing",
        "Blender",
        "Cat",
        "Dishes",
        "Dog",
        "Electric_shaver_toothbrush",
        "Frying",
        "Running_water",
        "Speech",
        "Vacuum_cleaner",
    ]
    
    batch = next(iter(model.val_dataloader()))
    model.validation_step(batch, 0)
    
    for i, (pred_sample, label) in enumerate(zip(model.val_steps_buffers[0][0]["pred_strong"], batch["label"])):
        print(pred_sample.shape, label.shape)

        for j in range(pred_sample.shape[0]):
            plt.cla()
            plt.clf()
            plt.title(f"example.{i}.{labels[j]}")
            plt.plot(pred_sample[j, :].tolist(), label=f"pred.{labels[j]}")
            plt.plot(label[j, :].tolist(), label=f"target.{labels[j]}")

            plt.tight_layout()
            plt.legend()        
            plt.savefig(f"example.{i}.{labels[j]}.png")


def main(args):
    cfg = OmegaConf.load(args.config)
    cfg.model["exp_dir"] = os.path.dirname(args.config)
    cfg.model["init_net"] = os.path.join("checkpoints", "last.ckpt")
    # model = None
    model = load_class_by_config(cfg.model)
    # print(model)
    # plot_pseudo_hist(model)
    plot_pseudo_mean(model)
    # plot_prediction_example(model)
    
    # batch = next(iter(model.val_dataloader()))
    # for batch in tqdm(model.val_dataloader()):
    #     model.validation_step(batch, 0)
    # model.on_validation_epoch_end()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
