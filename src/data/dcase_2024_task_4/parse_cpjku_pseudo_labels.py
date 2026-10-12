import os
from tqdm import tqdm
tqdm.pandas()
import pandas as pd
import numpy as np
import json
import sys
import argparse
import sed_eval
import sed_scores_eval
from sed_scores_eval import collar_based, intersection_based, segment_based
from omegaconf import OmegaConf
from src.utils import load_class_by_config
import tempfile
import h5py
import torch
import torch.nn.functional as F
from scipy.ndimage import median_filter


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5-path", type=str, required=True)
    parser.add_argument("--ground-truth-tsv-path", type=str, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    ground_truth_df = pd.read_csv(args.ground_truth_tsv_path, sep="\t")
    filename_to_duration = {os.path.splitext(row["filename"])[0]: row["duration"] 
                            for row in tqdm(ground_truth_df.iloc, total=len(ground_truth_df))}
    
    median_window = [3, 9, 9, 5, 5, 5, 9, 7, 11, 9, 7, 3, 9, 13, 7, 1, 13, 3, 13, 7, 5, 5, 1, 13, 17, 13, 15]
    
    scores_dir = os.path.join(args.save_dir, "scores")
    os.makedirs(scores_dir, exist_ok=True)
    
    save_torch_strong_logits_dir = os.path.join(args.save_dir, "strong_logits")
    os.makedirs(save_torch_strong_logits_dir, exist_ok=True)
    
    save_torch_weak_logits_dir = os.path.join(args.save_dir, "weak_logits")
    os.makedirs(save_torch_weak_logits_dir, exist_ok=True)
    
    save_manifest_tsv_path = os.path.join(args.save_dir, "manifest.tsv")
    ground_truth_df["pseudo_strong_logits"] = ground_truth_df.apply(
        lambda x: os.path.join("strong_logits", os.path.splitext(os.path.basename(x["filename"]))[0] + ".pt"),
        axis=1
    )
    ground_truth_df["pseudo_weak_logits"] = ground_truth_df.apply(
        lambda x: os.path.join("weak_logits", os.path.splitext(os.path.basename(x["filename"]))[0] + ".pt"),
        axis=1
    )
    ground_truth_df.to_csv(save_manifest_tsv_path, sep="\t", index=False)

    print(len(ground_truth_df))

    n_skipped = 0

    with h5py.File(args.hdf5_path) as file:
        print(len(file["filenames"]))
        for filename, strong_logits, weak_logits in tqdm(zip(
            file["filenames"],
            file["strong_logits"],  # [T, n_labels]
            file["weak_logits"]     # [n_labels]
        ), total=len(file["filenames"])):
            print(filename)
            if filename not in filename_to_duration:
                n_skipped += 1
                continue
            
            save_torch_strong_logits_path = os.path.join(save_torch_strong_logits_dir, filename + ".pt")
            save_torch_weak_logits_path = os.path.join(save_torch_weak_logits_dir, filename + ".pt")
            
            torch.save(strong_logits[:, :10], save_torch_strong_logits_path)
            torch.save(weak_logits[:10], save_torch_weak_logits_path)
            
            strong_probs = F.sigmoid(torch.tensor(strong_logits))[:, :10].numpy()  # [T, n_labels]
            T = strong_probs.shape[0]
            
            strong_probs = np.array([median_filter(strong_probs[:, i], size=(median_window[i],)) for i in range(strong_probs.shape[1])]).T
            
            duration = filename_to_duration[filename]
            sed_scores_eval.io.write_sed_scores(
                strong_probs,
                os.path.join(scores_dir, filename + ".tsv"),
                timestamps=np.arange(T + 1) * duration / T,
                event_classes=[
                    "Alarm_bell_ringing",
                    "Blender",
                    "Cat",
                    "Dishes",
                    "Dog",
                    "Electric_shaver_toothbrush",
                    "Frying",
                    "Running_water",
                    "Speech",
                    "Vacuum_cleaner"
                ]
            )

    print(f"number of skipped wavs = {n_skipped}")


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
