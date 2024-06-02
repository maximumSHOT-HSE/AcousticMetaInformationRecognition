import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from omegaconf import OmegaConf
from src.utils import load_class_by_args
from multiprocessing import Pool
import torch


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding-model-config-path", type=str, required=True)
    parser.add_argument("--checkpoint-path", type=str, required=True)
    parser.add_argument("--src-manifest-tsv-path", type=str, required=True)
    parser.add_argument("--src-wavs-dir", type=str, required=True)
    parser.add_argument("--tgt-manifest-tsv-path", type=str, required=True)
    parser.add_argument("--save-embeddings-dir-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    cfg = OmegaConf.load(args.embedding_model_config_path)
    cfg.emb_model.checkpoint_path = args.checkpoint_path
    
    emb_model = load_class_by_args(cfg.emb_model)

    def F(params):
        src_wav_path, tgt_emb_file = params
        emb = emb_model.get_embeddings(src_wav_path).cpu()
        torch.save(emb, tgt_emb_file)

    df = pd.read_csv(args.src_manifest_tsv_path, sep="\t")
    df["emb_filename"] = df.apply(lambda x: os.path.splitext(x["filename"])[0] + ".pt", axis=1)

    os.makedirs(args.save_embeddings_dir_path, exist_ok=True)

    params = []
    for row in df.iloc:
        src_wav_path = os.path.join(args.src_wavs_dir, row["filename"])
        if os.path.exists(src_wav_path):
            tgt_emb_file = os.path.join(args.save_embeddings_dir_path, row["emb_filename"])
            params.append((src_wav_path, tgt_emb_file))

    for p in tqdm(params):
        F(p)

    df.to_csv(args.tgt_manifest_tsv_path, sep="\t", index=False)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
