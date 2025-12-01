import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
import multiprocessing as mp
from pathlib import Path
from pydub import AudioSegment
import librosa
from pandarallel import pandarallel
pandarallel.initialize(nb_workers=8, progress_bar=True)


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    # wav_path, scene_label, duration
    
    for part in ["train", "evaluate"]:
        df = pd.read_csv(os.path.join(args.dir, "evaluation_setup", f"fold1_{part}.csv"), sep="\t")
        df = df.rename(columns={"filename": "wav_path"})
        df["wav_path"] = df.apply(lambda x: os.path.abspath(os.path.join(args.dir, x["wav_path"])), axis=1)
        df["duration"] = df.parallel_apply(lambda x: librosa.get_duration(path=x["wav_path"]), axis=1)
        df.to_csv(os.path.join(args.dir, f"manifest.{part}.tsv"), sep="\t", index=False)
    

if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
