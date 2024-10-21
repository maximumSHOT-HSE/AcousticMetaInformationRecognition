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
    parser.add_argument("--colors", type=str, required=True, nargs="+")
    parser.add_argument("--save-png-path", type=str, required=True)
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
    
    for i, (x, y) in enumerate(zip(xs, ys)):
        ok = 1
        for j, (x2, y2) in enumerate(zip(xs, ys)):
            if i == j:
                continue
            if (x <= x2 and y < y2) or (x < x2 and y <= y2):
                ok = 0
                break
            if x == x2 and y == y2 and j < i:
                ok = 0
                break
        if ok:
            new_xs.append(x)
            new_ys.append(y)

    perm = list(range(len(new_xs)))
    perm.sort(key=lambda i: new_xs[i])
    
    return [new_xs[i] for i in perm], [new_ys[i] for i in perm]


def main(args):
    
    plt.figure(figsize=(5, 5))
    
    x_metric_name = "val/ds_id_1.f_measure.real"
    y_metric_name = "val/ds_id_0.tot_accuracy_score"
    
    all_xs = []
    all_ys = []
    
    for tf_events_path, exp_name, color in zip(args.tf_events_paths, args.exp_names, args.colors):
        # if exp_name.endswith("64_128"):
        #     continue
    
        event_acc = EventAccumulator(tf_events_path)
        event_acc.Reload()
        
        y_events = list(sorted(event_acc.Scalars(y_metric_name), key=lambda e: e.step))
        try:
            x_events = list(sorted(event_acc.Scalars(x_metric_name), key=lambda e: e.step))
        except:
            x_events = None
        
        assert x_events is None or [e.step for e in x_events] == [e.step for e in y_events]
        
        xs = [e.value for e in x_events] if x_events is not None else [0 for _ in y_events]
        ys = [e.value for e in y_events]
        
        xs = [round(x, 3) for x in xs]
        ys = [round(y, 3) for y in ys]
        
        xs = [(x if x > 0.2 else 0) for x in xs]
        ys = [(y if y > 0.2 else 0) for y in ys]
        
        if len(xs) == 0:
            continue
        
        xs, ys = get_pareto_front(xs, ys)

        assert len(xs) > 0

        all_xs += xs
        all_ys += ys

        plt.scatter(xs, ys, s=100, marker="x", c=color)
        plt.plot(xs, ys, label=exp_name, c=color)
        
        print(exp_name)
        for x, y in zip(xs, ys):
            print("\t", x, y, round(0.477 - x, 3), round(0.563 - y, 3), round(0.482 - x, 3))
    
    # plt.scatter([0.604], [0], s=100, marker="x", label="")
    # plt.plot([0.604], [0], label="sota-sed")
    
    all_xs += [0.604]
    all_ys += [0]
    
    # all_xs = list(sorted(set(all_xs)))
    # all_ys = list(sorted(set(all_ys)))
    
    plt.xlabel("SED EVENT BASED F1-SCORE")
    plt.ylabel("ASC F1-SCORE")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.grid(True)
    plt.savefig(args.save_png_path)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
