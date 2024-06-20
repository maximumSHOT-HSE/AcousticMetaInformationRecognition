import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from pydub import AudioSegment


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-audio-dir", type=str, required=True)
    parser.add_argument("--tgt-audio-dir", type=str, required=True)
    parser.add_argument("--segment-len-secs", type=float, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    os.makedirs(args.tgt_audio_dir, exist_ok=True)
    segment_len_ms = int(args.segment_len_secs) * 1_000
    for f in tqdm(os.listdir(args.src_audio_dir), total=len(os.listdir(args.src_audio_dir))):
        src_wav_path = os.path.join(args.src_audio_dir, f)
        src_wav = AudioSegment.from_wav(src_wav_path)
        for j, i in enumerate(range(0, len(src_wav), segment_len_ms)):
            if i + segment_len_ms > len(src_wav):
                break
            src_wav_segment = src_wav[i: i + segment_len_ms]
            tgt_wav_path = os.path.join(args.tgt_audio_dir, os.path.splitext(f)[0] + f".{j}.wav")
            src_wav_segment.export(tgt_wav_path, format="wav")


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
