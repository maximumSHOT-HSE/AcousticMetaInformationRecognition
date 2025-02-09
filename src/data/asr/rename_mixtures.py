import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from collections import defaultdict


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, required=True)
    parser.add_argument("--meta", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    with open(args.meta, "r") as fd:
        data = json.load(fd)
    
    print(len(data))


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
