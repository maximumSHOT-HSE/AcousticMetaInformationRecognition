import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from omegaconf import OmegaConf
from hydra.utils import instantiate
import torch


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-1", type=str, required=True)
    parser.add_argument("--config-2", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def get_network(cfg_path):
    cfg = OmegaConf.load(cfg_path)
    return instantiate(cfg.model.net)


def print_params(model):
    for name, param in model.named_parameters():
        print(name, "\t", param.mean())


def rename_layer_id(state_dict, l_was, l_will):
    return {
        k \
            .replace(f"{l_was}.", f"{l_will}.") \
            .replace(f"conv{l_was}.", f"conv{l_will}.") \
            .replace(f"batchnorm{l_was}.", f"batchnorm{l_will}."): v
        for k, v in state_dict.items()
    }


def main(args):
    net1 = get_network(args.config_1)
    net2 = get_network(args.config_2)
    
    print(net1)
    print(net2)
    
    print("=" * 100)
    print_params(net1)
    print("=" * 100)
    print_params(net2)
    print("=" * 200)

    tot = 8
    l1 = len(net1.common.cnn)
    l2 = len(net2.common.cnn)
    lcp = min(l1, l2)

    for i in range(l1):
        if i < l2:
            net1.common.cnn[i].load_state_dict(net2.common.cnn[i].state_dict())
        else:
            net1.common.cnn[i].load_state_dict(rename_layer_id(net2.task_specific[0].cnn.cnn[i - l2].state_dict(), i - l2, i))

    for i in range(l1, tot):
        if i < l2:
            net1.task_specific[0].cnn.cnn[i - l1].load_state_dict(rename_layer_id(net2.common.cnn[i].state_dict(), i, i - l1))
        else:
            net1.task_specific[0].cnn.cnn[i - l1].load_state_dict(rename_layer_id(net2.task_specific[0].cnn.cnn[i - l2].state_dict(), i - l2, i - l1))

    net1.task_specific[0].attn_fc.load_state_dict(net2.task_specific[0].attn_fc.state_dict())
    net1.task_specific[0].fc.load_state_dict(net2.task_specific[0].fc.state_dict())

    net1.train()
    net2.train()

    print("=" * 100)
    print_params(net1)
    print("=" * 100)
    print_params(net2)
    print("=" * 200)

    x = torch.randn((16, 1, 101, 64))
    print(f"x = {x.shape}")
    y1 = net1(task_id=0, x=x)
    y2 = net2(task_id=0, x=x)
    print("~" * 50)
    print(y1)
    print("~" * 50)
    print(y2)
    print("~" * 50)
    print(f"ERROR = {abs(y1 - y2).max()}")


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
