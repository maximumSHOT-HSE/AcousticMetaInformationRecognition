import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from src.utils import load_class_by_args
from omegaconf import OmegaConf
import torch
from copy import deepcopy


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mtl-config-path", type=str, required=True)
    parser.add_argument("--stl-config-path", type=str, required=True)
    parser.add_argument("--stl-ckpt-path", type=str, required=True)
    parser.add_argument("--save-mtl-state-dict", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def calculate_mean_weight(params):
    return np.mean([x.detach().cpu().numpy().mean() for x in params.values()])


def print_model_weights_keys(model):
    for k in sorted(model.state_dict()):
        print(k)


def find_all_ints(s):
    return "".join([c for c in s if "0" <= c <= "9"])


def main(args):
    mtl_cfg = OmegaConf.load(args.mtl_config_path)
    stl_cfg = OmegaConf.load(args.stl_config_path)
    
    mtl_net = load_class_by_args(mtl_cfg.model.net)
    stl_net = load_class_by_args(stl_cfg.model.net)
    
    print("before", calculate_mean_weight(stl_net.state_dict()))
    
    W = torch.load(args.stl_ckpt_path, map_location="cpu")
    # stl_state_dict = {k[len("teacher_net."):]: v for k, v in W["state_dict"].items() if k.startswith("teacher_net.")}
    stl_state_dict = {k[len("net."):]: v for k, v in W["state_dict"].items() if k.startswith("net.")}
    print("expected", calculate_mean_weight(stl_state_dict))
    
    stl_net.load_state_dict(stl_state_dict)

    print("after", calculate_mean_weight(stl_net.state_dict()))
    
    task_ids = mtl_net.get_task_ids_by_class_type(type(stl_net))
    assert len(task_ids) == 1
    task_id = task_ids[0]
    
    print("=" * 30 + f" mtl model " + "=" * 30)
    print_model_weights_keys(mtl_net)
    
    print("=" * 30 + "stl model" + "=" * 30)
    print_model_weights_keys(stl_net)    
    
    new_mtl_state_dict = deepcopy(mtl_net.state_dict())
    
    for k in mtl_net.state_dict():
        if k.startswith("common."):
            stl_k = "cnn." + k[len("common."):]
        elif k.startswith("task_specific"):
            if int(k.split(".")[1]) != task_id:
                continue
            stl_k = ".".join(k.split(".")[2:])
            if stl_k.startswith("cnn."):
                sx = find_all_ints(stl_k)
                new_sx = str(int(sx) + 7)
                stl_k = stl_k.replace(sx, new_sx)
        assert stl_k in stl_net.state_dict(), f"{k} | {stl_k}"
        new_mtl_state_dict[k] = stl_net.state_dict()[stl_k]
    
    print("mtl before", calculate_mean_weight(mtl_net.state_dict()))
    mtl_net.load_state_dict(new_mtl_state_dict)
    print("mtl after", calculate_mean_weight(mtl_net.state_dict()))
    
    x = torch.randn(1, 1, 1001, 128)
    
    print("=" * 20 + " infer stl " + "=" * 20)
    stl_output = stl_net(x)
    print("=" * 20 + " infer mtl " + "=" * 20)
    mtl_output = mtl_net(task_id=task_id, x=x)
    print("=" * 60)

    if not isinstance(stl_output, tuple):
        stl_output = tuple([stl_output])
        mtl_output = tuple([mtl_output])
    
    print(stl_output[0].shape)
    print(mtl_output[0].shape)

    for i in range(len(stl_output)):
        print(i, torch.max(abs(stl_output[i] - mtl_output[i])))
        print(stl_output[i])
        print(mtl_output[i])
    
    torch.save(mtl_net.state_dict(), args.save_mtl_state_dict)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
