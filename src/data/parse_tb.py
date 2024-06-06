import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tf-events-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def find_event_with_max_metric_values(event_acc, metric_name):
    max_metric_event = max(event_acc.Scalars(metric_name), key=lambda x: x.value if not np.isnan(x.value) else 0)
    return max_metric_event


def get_metric_value_by_step(event_acc, metric_name, step):
    for row in event_acc.Scalars(metric_name):
        if row.step == step:
            return round(row.value, 4)


def main(args):
    event_acc = EventAccumulator(args.tf_events_path)
    event_acc.Reload()
    
    target_metric = "val/ds_id_1.psds1_median_filter_size.real"
    others_metrics = [
        target_metric,
        "val/ds_id_1.f_measure.real",
        "val/ds_id_0.tot_accuracy_score"
    ]
    
    max_metric_step = find_event_with_max_metric_values(event_acc, target_metric).step
    
    print(f"max_metric_step:", max_metric_step)
    for metric_name in others_metrics:
        print(f"\t{metric_name} -> {get_metric_value_by_step(event_acc, metric_name, max_metric_step)} "
              f"({find_event_with_max_metric_values(event_acc, metric_name)})")


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
