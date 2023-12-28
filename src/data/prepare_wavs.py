import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
import librosa
from pandarallel import pandarallel


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-manifest-tsv-path", type=str, required=True)
    parser.add_argument("--src-dir-path", type=str, required=True)
    parser.add_argument("--tgt-manifest-tsv-path", type=str, required=True)
    parser.add_argument("--tgt-dir-path", type=str, required=True)
    parser.add_argument("--sr", type=int, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def prepare_wav(x, args):
    src_wav_path = os.path.join(args.src_dir_path, x["filename"])
    sig, _ = librosa.load(src_wav_path, sr=args.sr, mono=True)
    tgt_sig_path = os.path.join(args.tgt_dir_path, f"{os.path.splitext(os.path.basename(x['filename']))[0]}.sr_{args.sr}.npy")
    np.save(tgt_sig_path, sig)
    return os.path.basename(tgt_sig_path)
    

def main(args):
    pandarallel.initialize()
    df = pd.read_csv(args.src_manifest_tsv_path, sep="\t")
    df["signal_filename"] = df.parallel_apply(lambda x: prepare_wav(x, args), axis=1)
    df.to_csv(args.tgt_manifest_tsv_path, index=False, sep="\t")


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
