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
    parser.add_argument("--tf-events-paths", type=str, required=True, nargs="+")
    parser.add_argument("--exp-names", type=str, required=True, nargs="+")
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


def get_pareto_front(xs, ys):
    new_xs = []
    new_ys = []
    
    for x, y in zip(xs, ys):
        ok = 1
        for x2, y2 in zip(xs, ys):
            if x < x2 and y < y2:
                ok = 0
                break
        if ok:
            new_xs.append(x)
            new_ys.append(y)

    perm = list(range(len(new_xs)))
    perm.sort(key=lambda i: new_xs[i])
    
    return [new_xs[i] for i in perm], [new_ys[i] for i in perm]


def main(args):
    
    x_metric_name = "val/ds_id_1.f_measure.real"
    y_metric_name = "val/ds_id_0.tot_accuracy_score"
    
    for tf_events_path, exp_name in zip(args.tf_events_paths, args.exp_names):
    
        event_acc = EventAccumulator(tf_events_path)
        event_acc.Reload()
        
        x_events = list(sorted(event_acc.Scalars(x_metric_name), key=lambda e: e.step))
        y_events = list(sorted(event_acc.Scalars(y_metric_name), key=lambda e: e.step))
        
        assert [e.step for e in x_events] == [e.step for e in y_events]
        
        xs = [e.value for e in x_events]
        ys = [e.value for e in y_events]
        
        xs, ys = get_pareto_front(xs, ys)
        
        plt.plot(xs, ys, label=exp_name)
    
    plt.xlabel(x_metric_name)
    plt.ylabel(y_metric_name)
    plt.legend()
    plt.tight_layout()
    plt.savefig("tmp.png")


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
