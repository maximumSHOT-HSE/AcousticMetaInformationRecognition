import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from omegaconf import OmegaConf
from collections import Counter


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    cfg = OmegaConf.load(args.cfg_path)
    cfg.data_root_dir = os.environ["SED_DATA_ROOT_DIR"]
    
    not_existed_wavs = []
    
    for part_name, part_params in cfg.parts.items():
        meta_file_path = os.path.join(cfg.data_root_dir, part_params["meta"])
        meta_df = pd.read_csv(meta_file_path, sep="\t").fillna("")

        print(part_name)
        for row in tqdm(meta_df.iloc, total=len(meta_df)):
            wav_path = os.path.join(cfg.data_root_dir, part_params["audio"], row["filename"])
            assert os.path.exists(wav_path), wav_path
        
        if "event_label" in meta_df.columns:
            print(Counter(meta_df["event_label"]))


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
