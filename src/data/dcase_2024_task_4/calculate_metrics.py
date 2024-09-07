import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
import sed_eval
from sed_scores_eval import collar_based, intersection_based, segment_based
from omegaconf import OmegaConf
from src.utils import load_class_by_config
import tempfile


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-truth-tsv-path", type=str, required=True)
    parser.add_argument("--scores-dir", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    ground_truth_df = pd.read_csv(args.ground_truth_tsv_path, sep="\t")
    durations_df = ground_truth_df[["filename", "duration"]]
    
    metrics = {}
    
    with tempfile.TemporaryDirectory() as tmpdir:
        durations_tsv_path = os.path.join(tmpdir, "durations.tsv")
        durations_df.to_csv(durations_tsv_path, sep="\t", index=False)
        
        psds1, single_class_psds, psd_roc, single_class_psd_rocs = intersection_based.psds(
            scores=args.scores_dir,
            ground_truth=args.ground_truth_tsv_path,
            audio_durations=durations_tsv_path,
            dtc_threshold=0.7,
            gtc_threshold=0.7,
            alpha_st=1,
            alpha_ct=0,
            cttc_threshold=None
        )

        metrics["psds1"] = psds1
        
        collar_based_metrics = collar_based.reference.metrics(
            scores=args.scores_dir,
            ground_truth=args.ground_truth_tsv_path,
            threshold=0.5,
            collar=0.2,
            offset_collar_rate=0.2,
        )
        avg_metrics = collar_based_metrics.results_class_wise_average_metrics()
        
        metrics["collar_based"] = avg_metrics
        
        print(json.dumps(metrics, indent=2))
        

if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
