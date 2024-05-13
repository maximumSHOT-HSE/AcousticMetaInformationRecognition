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
    parser.add_argument("--inference-dir", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def main(args):
    cfg = OmegaConf.load(os.path.join(args.inference_dir, "inference_config.yaml"))
    data_cfg = OmegaConf.load(cfg.model.val_ds.data_config_path)
    for part_name, part_params in data_cfg.parts.items():
        assert len(part_params.sub_parts) == 1
        for median_filter_size in cfg.model.postprocessing.median_filter.sizes:
            scores_dir = os.path.join(args.inference_dir, "scores", part_name, f"median_filter_{median_filter_size}")
            ground_truth_tsv_path = os.path.join(os.environ["SED_DATA_ROOT_DIR"], part_params.sub_parts[0].meta)
            df = pd.read_csv(ground_truth_tsv_path, sep="\t")
            with tempfile.TemporaryDirectory() as tmpdirname:
                durations_tsv_path = os.path.join(tmpdirname, "durations.tsv")
                df[["filename", "duration"]].drop_duplicates().to_csv(durations_tsv_path, sep="\t", index=False)

                psds1, _, _, _ = intersection_based.psds(
                    scores=scores_dir,
                    ground_truth=ground_truth_tsv_path,
                    audio_durations=durations_tsv_path, 
                    dtc_threshold=0.7, 
                    gtc_threshold=0.7,
                    alpha_st=1,
                    alpha_ct=0,
                    max_efpr=100,
                )
                
                psds2, _, _, _ = intersection_based.psds(
                    scores=scores_dir,
                    ground_truth=ground_truth_tsv_path,
                    audio_durations=durations_tsv_path, 
                    dtc_threshold=0.1, 
                    gtc_threshold=0.1,
                    alpha_st=1,
                    cttc_threshold=0.3,
                    alpha_ct=0.5,
                    max_efpr=100,
                )

                print(f"PART = {part_name} | median_filter_size = {median_filter_size}", flush=True)
                print(f"PSDS1: {psds1}", flush=True)
                print(f"PSDS2: {psds2}", flush=True)

                collar_based_metrics = collar_based.reference.metrics(
                    scores=scores_dir,
                    ground_truth=ground_truth_tsv_path,
                    threshold=0.5,
                    collar=0.2,
                    offset_collar_rate=0.2,
                )

                print(collar_based_metrics, flush=True)
                
                segment_based_metrics = segment_based.reference.metrics(
                    scores=scores_dir,
                    ground_truth=ground_truth_tsv_path,
                    threshold=0.5,
                    segment_length=1.
                )

                print(segment_based_metrics, flush=True)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
