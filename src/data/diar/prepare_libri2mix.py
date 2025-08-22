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
    parser.add_argument("--mixture-csv", type=str, required=True)
    parser.add_argument("--meta-rttm", type=str, required=True)
    parser.add_argument("--sr", type=int, required=False, default=16_000)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    df = pd.read_csv(args.mixture_csv)
    df["duration"] = df["length"] / args.sr
    df["wav_path"] = df["mixture_path"]
    
    fid_to_speech_segments = defaultdict(list)
    with open(args.meta_rttm, "r") as fd:
        for line in fd:
            parts = [p for p in line.split(" ") if len(p) > 0]
            fid = f"{parts[7]}-{parts[1]}"
            l_sec = float(parts[3])
            r_sec = l_sec + float(parts[4])
            fid_to_speech_segments[fid].append((l_sec, r_sec))

    for fid, speech_segments in fid_to_speech_segments.items():
        for l, r in speech_segments:
            assert 0 <= l <= r
        for i in range(1, len(speech_segments)):
            assert speech_segments[i - 1][1] <= speech_segments[i][0]

    df["s1_ID"] = df.apply(lambda x: x["mixture_ID"].split("_")[0], axis=1)
    df["s2_ID"] = df.apply(lambda x: x["mixture_ID"].split("_")[1], axis=1)
    
    for row in df.iloc:
        for c in ["s1", "s2"]:
            assert row[f"{c}_ID"] in fid_to_speech_segments

    df["s1_speech"] = df.apply(lambda x: fid_to_speech_segments[x["s1_ID"]], axis=1)
    df["s2_speech"] = df.apply(lambda x: fid_to_speech_segments[x["s2_ID"]], axis=1)

    cnt = 0
    for row in df.iloc:
        for c in ["s1", "s2"]:
            cnt += int(row[f"{c}_ID"] not in fid_to_speech_segments)
            for l, r in row[f"{c}_speech"]:
                assert r <= row["duration"]
    
    print(df.iloc[0])
    df.to_csv(os.path.splitext(args.mixture_csv)[0] + ".manifest.tsv", sep="\t", index=False)
    

if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
