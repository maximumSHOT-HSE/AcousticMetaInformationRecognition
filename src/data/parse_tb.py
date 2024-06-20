import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib.pyplot as plt


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tf-events-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def find_event_with_max_metric_values(event_acc, metric_name, max_value: int = 1e9):
    max_metric_event = max(
        event_acc.Scalars(metric_name), 
        key=lambda x: x.value if not np.isnan(x.value) and x.value <= max_value else 0
    )
    return max_metric_event


def get_metric_value_by_step(event_acc, metric_name, step):
    for row in event_acc.Scalars(metric_name):
        if row.step == step:
            return round(row.value, 4)



def find_steps_with_metric_values_in_range(event_acc, metric_name, min_value, max_value):
    return [
        e.step
        for e in event_acc.Scalars(metric_name)
        if min_value <= e.value <= max_value
    ]


def find_events_with_max_metric_values_among_given_steps(event_acc, metric_name, steps):
    possible_steps = set(steps)
    return max([
        e
        for e in event_acc.Scalars(metric_name)
        if e.step in possible_steps
    ], key=lambda e: e.value)


def main(args):
    event_acc = EventAccumulator(args.tf_events_path)
    event_acc.Reload()
    
    # y_metric_name = "val/ds_id_1.f_measure.real"
    # x_metric_name = "val/ds_id_0.tot_accuracy_score"
    
    # x_metric_name = "val/tot_accuracy_score"
    # y_metric_name = "val/tot_accuracy_score"
    
    x_metric_name = "val/ds_id_0.tot_accuracy_score"
    y_metric_name = "val/ds_id_0.tot_accuracy_score"
    
    # x_metric_name = "val/tot_accuracy_score"
    # y_metric_name = "val/tot_accuracy_score"
    
    max_x_event = find_event_with_max_metric_values(event_acc, x_metric_name)
    max_x_value = max_x_event.value
    min_x_value = max_x_event.value - 0.01
    
    # min_x_value = 0.39
    # max_x_value = 0.5
    
    steps = find_steps_with_metric_values_in_range(event_acc, x_metric_name, min_x_value, max_x_value)
    
    max_y_event = find_events_with_max_metric_values_among_given_steps(event_acc, y_metric_name, steps)
    
    y_value = max_y_event
    x_value = get_metric_value_by_step(event_acc, x_metric_name, max_y_event.step)
    
    print(f"{x_metric_name} -> {x_value}")
    print(f"{y_metric_name} -> {y_value}")
    
    # x_events = list(sorted(event_acc.Scalars(x_metric_name), key=lambda e: e.step))
    # y_events = list(sorted(event_acc.Scalars(y_metric_name), key=lambda e: e.step))
    
    # assert [e.step for e in x_events] == [e.step for e in y_events]
    
    # plt.scatter([e.value for e in x_events], [e.value for e in y_events])
    # plt.xlabel(x_metric_name)
    # plt.ylabel(y_metric_name)
    # plt.tight_layout()
    # plt.savefig("tmp2.png")


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
