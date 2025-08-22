import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from pathlib import Path
import librosa
from pandarallel import pandarallel
pandarallel.initialize(nb_workers=8, progress_bar=True)


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def build_pandas(wav_list):
    df = pd.DataFrame.from_dict({
        "wav_path": wav_list,
        "word": [os.path.basename(os.path.dirname(f)) for f in wav_list]
    })
    df = df.head(10)
    df["duration"] = df.parallel_apply(lambda x: librosa.get_duration(path=x["wav_path"]), axis=1)
    return df


def main(args):
    all_list = list(map(str, Path(args.dir).rglob("*.wav")))
    
    with open(os.path.join(args.dir, "testing_list.txt"), "r") as fd:
        test_list = [os.path.join(args.dir, line.strip()) for line in fd]
    
    with open(os.path.join(args.dir, "validation_list.txt"), "r") as fd:
        val_list = [os.path.join(args.dir, line.strip()) for line in fd]
    
    assert len(all_list) > 0
    assert len(test_list) > 0
    assert len(val_list) > 0
    
    assert len(set(test_list) & set(val_list)) == 0
    assert len(set(test_list) & set(all_list)) == len(test_list)
    assert len(set(val_list) & set(all_list)) == len(val_list)

    train_list = list(set(all_list) - set(test_list) - set(val_list))
    
    assert len(train_list) > 0
    assert len(set(test_list) & set(train_list)) == 0
    assert len(set(val_list) & set(train_list)) == 0
    
    test_df = build_pandas(test_list)
    val_df = build_pandas(val_list)
    train_df = build_pandas(train_list)

    test_df.to_csv(os.path.join(args.dir, "manifest.test.tsv"), sep="\t", index=False)
    val_df.to_csv(os.path.join(args.dir, "manifest.val.tsv"), sep="\t", index=False)
    train_df.to_csv(os.path.join(args.dir, "manifest.train.tsv"), sep="\t", index=False)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
