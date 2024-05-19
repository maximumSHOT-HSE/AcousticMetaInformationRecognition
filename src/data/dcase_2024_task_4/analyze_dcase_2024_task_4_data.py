import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from omegaconf import OmegaConf
from collections import defaultdict, Counter
import librosa
import matplotlib.pyplot as plt
import seaborn as sns


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg-path", type=str, required=True)
    parser.add_argument("--report-dir", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def pretty_print_counter(c):
    max_len = max(len(k) for k in c.keys())
    for k, v in sorted(c.items(), key=lambda x: x[1], reverse=True):
        print("\t", " " * (max_len - len(k)) + k, v)


def pretty_print_key_to_values_dict(c):
    stat_data = defaultdict(list)
    for k, v in sorted(c.items(), key=lambda x: x[1], reverse=True):
        stat_data["label"].append(k)
        stat_data["min"].append(round(np.min(v), 3))
        stat_data["max"].append(round(np.max(v), 3))
        stat_data["mean"].append(round(np.mean(v), 3))
        stat_data["std"].append(round(np.std(v), 3))
    print(pd.DataFrame.from_dict(stat_data))


def main(args):
    cfg = OmegaConf.load(args.cfg_path)
    cfg.data_root_dir = os.environ["SED_DATA_ROOT_DIR"]
    
    os.makedirs(args.report_dir, exist_ok=True)
    
    for part_name, part_data in cfg.parts.items():
        if part_data.type == "unlabel":
            continue
        for sub_part in part_data.sub_parts:
            meta_tsv_path = os.path.join(cfg.data_root_dir, sub_part.meta)
            sub_part_name = os.path.splitext(os.path.basename(meta_tsv_path))[0]
            print(part_name, sub_part_name)
            
            sub_part_dir = os.path.join(args.report_dir, part_name, sub_part_name)
            os.makedirs(sub_part_dir, exist_ok=True)
            
            df = pd.read_csv(meta_tsv_path, sep="\t")
            
            durations_data = defaultdict(list)
            for row in df.iloc:
                labels = [row["event_label"]] if part_data.type == "strong" else row["event_labels"].split(",")
                for label in labels:
                    durations_data["label"].append(label)
                    durations_data["duration"].append(row["duration"])
                     
            durations_df = pd.DataFrame.from_dict(durations_data).sort_values(by=["label"])

            plt.cla()
            plt.clf()
            plt.title(f"{part_name}/{sub_part_name} -> duration")
            sns.violinplot(data=durations_df, y="duration", x="label")
            plt.tight_layout()
            plt.savefig(os.path.join(sub_part_dir, "durations_hist.png"))
            
            plt.cla()
            plt.clf()
            plt.title(f"{part_name}/{sub_part_name} -> count")
            sns.histplot(data=durations_df, y="label")
            plt.tight_layout()
            plt.savefig(os.path.join(sub_part_dir, "count_hist.png"))
            

if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
