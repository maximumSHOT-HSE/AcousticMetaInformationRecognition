import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
import torch


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-ckpt-path", type=str, required=True)
    parser.add_argument("--tgt-ckpt-path", type=str, required=True)
    parser.add_argument("--weight-substr", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    src_ckpt = torch.load(args.src_ckpt_path, map_location="cpu")
    
    for k in src_ckpt["state_dict"]:
        if args.weight_substr in k:
            print(f"Zero {k}")
            src_ckpt["state_dict"][k] *= 0

    torch.save(src_ckpt, args.tgt_ckpt_path)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
