import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
import tempfile
import sentencepiece as spm


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-tsv-path", type=str, required=True)
    parser.add_argument("--vocab-size", type=int, required=False, default=128)
    parser.add_argument("--save-model-dir", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    df = pd.read_csv(args.train_tsv_path, sep="\t")
    
    with tempfile.TemporaryDirectory(dir=".") as tmpdir:
        f = os.path.join(tmpdir, "texts.txt")
        with open(f, "w") as fd:
            for row in df.iloc:
                fd.write(f"{row['text']}\n")
        
        os.makedirs(args.save_model_dir)
        model_prefix = os.path.join(args.save_model_dir, f"model")
        spm.SentencePieceTrainer.Train(
            f"--input={f} "
            f"--model_prefix={model_prefix} "
            f"--vocab_size={args.vocab_size} "
        )


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
