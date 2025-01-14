import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, required=True)
    parser.add_argument("--save-manifest-tsv-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    data = defaultdict(list)
    for txt_f in tqdm(Path(args.dir).rglob("*.txt")):
        with open(txt_f, "r") as fd:
            for line in fd:
                line = line.strip()
                sep_pos = line.find(" ")

                flac_path = os.path.relpath(txt_f.parent / f"{line[:sep_pos]}.flac", args.dir)
                text = line[sep_pos + 1:].lower()

                data["filename"].append(flac_path)
                data["text"].append(text)

    df = pd.DataFrame.from_dict(data)
    df.to_csv(args.save_manifest_tsv_path, sep="\t", index=False)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
