import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
import multiprocessing
from pathlib import Path
from pydub import AudioSegment


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-wavs-dir", type=str, required=True)
    parser.add_argument("--tgt-wavs-dir", type=str, required=True)
    parser.add_argument("--seg-len-sec", type=float, required=False, default=1.0)
    parser.add_argument("--n-threads", type=int, required=False, default=multiprocessing.cpu_count())
    return parser


def parse_args():
    return get_parser().parse_args()


def cut_wav(params):
    src_wav, tgt_wavs_dir, seg_len_sec = params
    seg_len_ms = int(seg_len_sec * 1e3)
    src = AudioSegment.from_file(src_wav)
    for i in range(0, len(src) - seg_len_ms + 1, seg_len_ms):
        cut = src[i: i + seg_len_ms]
        tgt_wav = os.path.join(tgt_wavs_dir, os.path.splitext(os.path.basename(src_wav))[0] + f".{i}.wav")
        cut.export(tgt_wav, format="wav")


def main(args):
    src_wavs = list(Path(args.src_wavs_dir).rglob("*.wav"))
    params = [(str(src_wav), args.tgt_wavs_dir, args.seg_len_sec) for src_wav in src_wavs]
    with multiprocessing.Pool(args.n_threads) as pool:
        pool.map(cut_wav, params)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
