import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
import matplotlib.pyplot as plt


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inference-dirs", type=str, nargs="+", required=True)
    parser.add_argument("--save-png-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    
    asc = []
    sed = []
    boundaries = []
    
    for inf_dir in args.inference_dirs:
        asc_metrics_json_path = os.path.join(inf_dir, "metrics.0.json")
        sed_metrics_json_path = os.path.join(inf_dir, "metrics.1.json")
        
        with open(asc_metrics_json_path, "r") as fd:
            asc_metrics = json.load(fd)
        
        with open(sed_metrics_json_path, "r") as fd:
            sed_metrics = json.load(fd)
        
        if True or "0.0" in inf_dir or ("alpha.0.0" in inf_dir and "0.0.ckpt" in inf_dir):
            boundaries.append((asc_metrics["tot_accuracy_score"], sed_metrics["f_measure.real"]))
        
        asc.append(asc_metrics["tot_accuracy_score"])
        sed.append(sed_metrics["f_measure.real"])
    
    plt.plot(asc, sed)
    plt.xlabel("ASC")
    plt.ylabel("SED")
    plt.scatter([x for x, y in boundaries], [y for x, y in boundaries], marker="x")
    plt.tight_layout()
    plt.savefig(args.save_png_path)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
