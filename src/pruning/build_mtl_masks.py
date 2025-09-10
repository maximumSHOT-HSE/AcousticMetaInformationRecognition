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
import torch.nn as nn
from collections import Counter


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mtl-config", type=str, required=True)
    parser.add_argument("--st-configs", type=str, nargs="+", required=True)
    parser.add_argument("--save-ckpt-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def load_net(cfg):
    net = instantiate(cfg.model.net)
    if cfg.model.net_ckpt_path is not None:
        load_state_dict(net, cfg.model.net_ckpt_path, "net.")
    return net


def rename_layer_id(state_dict, l_was, l_will):
    return {
        k \
            .replace(f"{l_was}.", f"{l_will}.") \
            .replace(f"conv{l_was}.", f"conv{l_will}.") \
            .replace(f"batchnorm{l_was}.", f"batchnorm{l_will}."): v
        for k, v in state_dict.items()
    }


def init_mtl_model_from_st_model(mtl_model, st_model, task_id):  
    l1 = len(mtl_model.common.cnn)
    t1 = l1 + len(mtl_model.task_specific[task_id].cnn.cnn)
    l2 = len(st_model.common.cnn)
    t2 = l2 + len(st_model.task_specific[0].cnn.cnn)
    assert t1 == t2
    tot = t1
    lcp = min(l1, l2)

    for i in range(l1):
        if i < l2:
            mtl_model.common.cnn[i].load_state_dict(st_model.common.cnn[i].state_dict(), strict=False)
        else:
            mtl_model.common.cnn[i].load_state_dict(rename_layer_id(st_model.task_specific[0].cnn.cnn[i - l2].state_dict(), i - l2, i), strict=False)

    for i in range(l1, tot):
        if i < l2:
            mtl_model.task_specific[task_id].cnn.cnn[i - l1].load_state_dict(rename_layer_id(st_model.common.cnn[i].state_dict(), i, i - l1), strict=False)
        else:
            mtl_model.task_specific[task_id].cnn.cnn[i - l1].load_state_dict(rename_layer_id(st_model.task_specific[0].cnn.cnn[i - l2].state_dict(), i - l2, i - l1), strict=False)
    
    if mtl_model.task_specific[task_id].attn_fc is not None:        
        mtl_model.task_specific[task_id].attn_fc.load_state_dict(st_model.task_specific[0].attn_fc.state_dict(), strict=False)
    else:
        mtl_model.common.attn_fc.load_state_dict(st_model.task_specific[0].attn_fc.state_dict(), strict=False)

    mtl_model.task_specific[task_id].fc.load_state_dict(st_model.task_specific[0].fc.state_dict(), strict=False)


def replace_weight_with_weight_orig(model):
    for name, module in model.named_modules():
        if not hasattr(module, "weight"):
            continue
        
        if isinstance(module, nn.BatchNorm2d):
            continue
        
        if "weight" in module._parameters:
            module.register_parameter(f"weight_orig", module.weight)
            del module._parameters["weight"]
        
        if "bias" in module._parameters:
            module.register_parameter(f"bias_orig", module.bias)
            del module._parameters["bias"]


def initialize_pruning_mask(model, amount, task_id):
    total_params = sum(p.numel() for p in model.parameters())
    all_weights_abs = []
    
    for name, module in model.named_modules():
        if not hasattr(module, "weight"):
            continue

        if isinstance(module, nn.BatchNorm2d):
            continue
        
        all_weights_abs.append(abs(module.cpu().weight.reshape(-1).numpy()))
        all_weights_abs.append(abs(module.cpu().bias.reshape(-1).numpy()))
    
    all_weights_abs = np.concatenate(all_weights_abs)
    print(f"LEN OF all_weights_abs = {len(all_weights_abs)}")
    sep = np.percentile(all_weights_abs, amount * 100)
    print(f"sep = {sep}")

    tot = 0
    sum_mask = 0
    for name, module in model.named_modules():
        if not hasattr(module, "weight"):
            continue

        tot += module.weight.numel()
        tot += module.bias.numel()
        
        if isinstance(module, nn.BatchNorm2d):
            continue

        weight_mask = (abs(module.weight) >= sep).to(module.weight)
        module.register_buffer(f"weight_mask_{task_id}", weight_mask)

        bias_mask = (abs(module.bias) >= sep).to(module.bias)
        module.register_buffer(f"bias_mask_{task_id}", bias_mask)
        
        sum_mask += weight_mask.sum() + bias_mask.sum()
    
    print(f"sum_mask = {sum_mask}")

    assert total_params == tot


def print_params(model):
    print("PARAMS")
    for name, param in model.named_parameters():
        print(name, "\t", param.mean())
    
    print("BUFFERS")
    for name, buf in model.named_buffers():
        print(name)
        print(buf)


def main(args):
    mtl_cfg = OmegaConf.load(args.mtl_config)
    st_cfgs = [OmegaConf.load(st_config) for st_config in args.st_configs]
    mtl_net = load_net(mtl_cfg)
    st_nets = [load_net(st_cfg) for st_cfg in st_cfgs]

    mtl_net.eval()
    for st_net in st_nets:
        st_net.eval()

    x = torch.randn((16, 1, 101, 64))
    
    print("BEFORE")
    print_params(mtl_net)

    with torch.no_grad():
        for task_id, st_net in enumerate(st_nets):
            init_mtl_model_from_st_model(mtl_net, st_net, task_id)
            mtl_y = mtl_net(task_id=task_id, x=x)
            st_y = st_net(task_id=0, x=x)
            assert abs(mtl_y - st_y).max() < 1e-9
            initialize_pruning_mask(mtl_net, amount=0.15, task_id=task_id)

    replace_weight_with_weight_orig(mtl_net)

    print("AFTER")
    print_params(mtl_net)

    mtl_model = instantiate(mtl_cfg.model)
    mtl_model.net = mtl_net
    
    mask_size = Counter()
    total_size = 0
    for k, v in mtl_model.state_dict().items():
        # if k.endswith("_orig"):
        #     total_size += v.numel()
            
        if "_mask_" in k:
            task_id = int(k[-1])
            mask_size[task_id] += v.sum()

            # if k.endswith("_mask_0"):
            #     orig_k = k[:-len("_mask_x")] + "_orig"
            #     total_size += mtl_net.state_dict()[orig_k].numel()
    
    print(f"mask_size = {mask_size}")
    print(f"total_size = {total_size}")
    
    torch.save({"state_dict": mtl_model.state_dict()}, args.save_ckpt_path)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
    print("OK")
