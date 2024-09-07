import os
from tqdm import tqdm
tqdm.pandas()
import pandas as pd
import numpy as np
import json
import sys
import argparse
from pydub import AudioSegment
from collections import defaultdict


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-manifest-tsv-path", type=str, required=True)
    parser.add_argument("--src-audio-dir", type=str, required=True)
    parser.add_argument("--tgt-manifest-tsv-path", type=str, required=True)
    parser.add_argument("--tgt-audio-dir", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    src_df = pd.read_csv(args.src_manifest_tsv_path, sep="\t")
    
    def F(x):
        f_parts = x["filename"].split("-")
        assert len(f_parts) == 6
        part_id = int(f_parts[-2])
        f_parts = f_parts[:-2] + f_parts[-1:]
        assert len(f_parts) == 5
        return "-".join(f_parts), part_id

    src_df[["group", "part_id"]] = src_df.progress_apply(F, axis="columns", result_type="expand")
    data = defaultdict(list)
    
    os.makedirs(args.tgt_audio_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.tgt_manifest_tsv_path), exist_ok=True)
    
    for group, group_df in tqdm(src_df.groupby(by="group"), total=len(set(src_df["group"]))):
        group_df = group_df.sort_values(by=["part_id"])
        assert len(group_df) == group_df["part_id"].max() - group_df["part_id"].min() + 1
        group_wav = AudioSegment.empty()
        for row in group_df.iloc:
              part_wav_path = os.path.join(args.src_audio_dir, row["filename"])
              part_wav = AudioSegment.from_wav(part_wav_path)
              group_wav += part_wav
        
        data["filename"].append(group)
        data["scene_label"].append(group.split("-")[0])
        data["duration"].append(len(group_wav) / 1_000)
        
        group_wav_path = os.path.join(args.tgt_audio_dir, group)
        group_wav.export(group_wav_path, format="wav")

    tgt_df = pd.DataFrame.from_dict(data)
    tgt_df.to_csv(args.tgt_manifest_tsv_path, sep="\t", index=False)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
