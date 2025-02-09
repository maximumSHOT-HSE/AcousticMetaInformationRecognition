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
    parser.add_argument("--rttm", type=str, required=True)
    parser.add_argument("--save-meta", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    
    # utts = {spk_id: [
    #  {
    #    "start": 0, 
    #    "stop": 1,
    #    "file": "",
    #    "words": [],
    #    "spk_id": 123,
    #    "chapter_id": 12,
    #    "utt_id": 1,
    #    ""
    # }
    # ]}
    
    data = defaultdict(lambda: defaultdict(list))

    with open(args.rttm, "r") as fd:
        for line in tqdm(fd):
            parts = [p for p in line.split(" ") if len(p) > 0]
            # fid = f"{parts[7]}-{parts[1]}"
            # l_sec = float(parts[3])
            # r_sec = l_sec + float(parts[4])
            
            start = float(parts[3])
            stop = start + float(parts[4])
            spk_id = parts[7]
            chapter_id, utt_part_id = parts[1].split("-")
            utt_id = f"{spk_id}-{chapter_id}-{utt_part_id}"
            file = f"{spk_id}/{chapter_id}/{utt_id}.flac"
            words = []
            
            utt_data = {
                "start": start,
                "stop": stop,
                "file": file,
                "words": words,
                "spk_id": spk_id,
                "chapter_id": chapter_id,
                "utt_id": utt_id
            }
            
            data[spk_id][file].append(utt_data)

    data = {spk: list(v.values()) for spk, v in data.items()}
    data = {spk: [list(sorted(v, key=lambda x: x["start"])) for v in vs] for spk, vs in data.items()}

    with open(args.save_meta, "w") as fd:
        json.dump(data, fd, indent=2)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
