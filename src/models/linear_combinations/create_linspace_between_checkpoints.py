import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
import torch
from copy import deepcopy


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpts", type=str, nargs="+", required=True)
    parser.add_argument("--dim-size", type=int, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def make_linear_combination(ws: list, alphas: list):
    assert len(ws) == len(alphas)
    assert len(ws) > 0
    
    keys = ws[0].keys()
    
    for i in range(1, len(ws)):
        assert keys == ws[i].keys()

    alpha_w = deepcopy(ws[0])

    for i, (w, alpha) in enumerate(zip(ws, alphas)):
        for k in keys:
            if i == 0:
                alpha_w[k] = w[k] * alpha
            else:
                alpha_w[k] += w[k] * alpha

    return alpha_w


def main(args):
    ckpts = [torch.load(ckpt, map_location="cpu") for ckpt in args.ckpts]
    ws = [ckpt["state_dict"] for ckpt in ckpts]
    
    def rec(i, alphas):
        if i + 1 == len(ws):
            alphas.append(1 - sum(alphas))
            save_ckpt_path = ".".join([str(round(alpha, 3)) for alpha in alphas])
            save_ckpt_path = os.path.join(args.save_dir, f"alpha.{save_ckpt_path}.ckpt")
            alpha_ckpt = deepcopy(ckpts[0])
            alpha_ckpt["state_dict"] = make_linear_combination(ws, alphas)
            torch.save(alpha_ckpt, save_ckpt_path)
            print(save_ckpt_path, flush=True)
        else:
            remaining = 1 - sum(alphas)
            for x in np.linspace(0, remaining, args.dim_size):
                rec(i + 1, alphas + [x])
    
    rec(0, [])


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
