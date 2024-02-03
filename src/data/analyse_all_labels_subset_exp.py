import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from src.data.get_exp_dirs import get_exp_dirs
from src.data.calc_metrics_from_tb import get_meta_info_from_tb
import seaborn as sns
import matplotlib.pyplot as plt
sns.set_theme(style="whitegrid")
from collections import defaultdict
from math import comb


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exps-root-dir-path", type=str, required=True)
    parser.add_argument("--report-dir-path", type=str, required=True)
    return parser


def parse_args():
    return get_parser().parse_args()


def retrieve_metrics_dict(exps_root_dir_path):
    data_dict = defaultdict(list)
    for n_labels in range(2, 11):
        subroot_dir_path = os.path.join(exps_root_dir_path, f"n_labels_{str(n_labels).zfill(2)}")
        finished_exp_dirs = get_exp_dirs(subroot_dir_path, finished_exps=True, tested_exps=True)
        print(f"{subroot_dir_path} = {len(finished_exp_dirs)} / {comb(10, n_labels)}")
        for finished_exp_dir in tqdm(finished_exp_dirs):
            with open(os.path.join(finished_exp_dir, "test_metrics.json"), "r") as fd:
                metrics_dict = json.load(fd)
            data_dict["n_labels"].append(n_labels)
            data_dict["f1_score"].append(metrics_dict["f1_score"])
            data_dict["model"].append("cp_mobile")
            data_dict["exp_name"].append(os.path.basename(finished_exp_dir))
    return data_dict


def save_boxplot(data_dict, save_path):
    df = pd.DataFrame.from_dict(data_dict)
    plt.clf()
    plt.cla()
    sns.boxplot(data=df, x="n_labels", y="f1_score")#, hue="model")
    plt.tight_layout()
    plt.savefig(save_path)
    


def save_low_median_high_plot(data_dict, save_path):
    
    low = [
        (2, 0.6920680244039024),
        (3, 0.6421875881867359),
        (5, 0.5886300709466835),
        (6, 0.560696279711058),
        (7, 0.5178986552929034),
        (8, 0.5211874033200077),
        (9, 0.5717956323085784),
        (10, 0.5822121879663771)
    ]
    
    median = []
    n_labels_to_f1 = defaultdict(list)
    for n_labels, f1 in zip(data_dict["n_labels"], data_dict["f1_score"]):
        n_labels_to_f1[n_labels].append(f1)
    for k, vs in n_labels_to_f1.items():
        median.append((k, np.median(vs)))
    median.sort(key=lambda x: x[0])
    
    high = [
        (2, 0.8967449601079323),
        (3, 0.8874728113073486),
        (5, 0.8730998796846592),
        (7, 0.7160083498346838),
        (8, 0.6697514991938996),
        (9, 0.6154885255067586),
        (10, 0.5822121879663771)
    ]
    
    print("LOW")
    for n_labels, f1 in low:
        print(n_labels, np.mean(np.array(n_labels_to_f1[n_labels]) <= f1))
    
    print("HIGH")
    for n_labels, f1 in high:
        print(n_labels, np.mean(np.array(n_labels_to_f1[n_labels]) <= f1))
    
    plt.clf()
    plt.cla()
    plt.plot([x for x, y in low], [y for x, y in low], label="low")
    plt.plot([x for x, y in median], [y for x, y in median], label="median")
    plt.plot([x for x, y in high], [y for x, y in high], label="high")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)


def calc_top_k_accuracy(exp_dir, k):
    predictions_filepath = os.path.join(exp_dir, "test_predictions.npy")
    labels_filepath = os.path.join(exp_dir, "test_labels.npy")
    
    test_predictions = np.load(predictions_filepath)
    labels = np.load(labels_filepath)
    
    top_2_pred_labels = []
    for logits in test_predictions:
        perm = list(range(len(logits)))
        perm.sort(key=lambda i: logits[i], reverse=True)
        top_2_pred_labels.append(perm[:k])

    top_k_accuracy = np.mean([int(l in ys) for l, ys in zip(labels, top_2_pred_labels)])
    print(top_k_accuracy)


def find_best_top_2_accuracy_among_splits(exps_root_dir):
    exps_dir = os.path.join(exps_root_dir, "n_labels_05")
    def F(c):
        if c == "0":
            return "1"
        elif c == "1":
            return "0"
        else:
            return c
    
    max_min_acc = 0
    max_mean_acc = 0
    max_max_acc = 0
        
    for exp_dir in os.listdir(exps_dir):
        rev_exp_dir = "".join([F(c) for c in exp_dir])
        
        exp_acc = json.load(open(os.path.join(exps_dir, exp_dir, "test_metrics.json"), "r"))["f1_score"]
        rev_exp_acc = json.load(open(os.path.join(exps_dir, rev_exp_dir, "test_metrics.json"), "r"))["f1_score"]
        
        min_acc = np.min([exp_acc, rev_exp_acc])
        mean_acc = np.mean([exp_acc, rev_exp_acc])
        max_acc = np.max([exp_acc, rev_exp_acc])
        
        max_min_acc = max(max_min_acc, min_acc)
        max_mean_acc = max(max_mean_acc, mean_acc)
        max_max_acc = max(max_max_acc, max_acc)

    print(max_min_acc)
    print(max_mean_acc)
    print(max_max_acc)



def find_monotonous_cases(exps_root_dir):
    data_dict = retrieve_metrics_dict(exps_root_dir)
    exp_name_to_f1 = {exp_name: f1 for f1, exp_name in zip(data_dict["f1_score"], data_dict["exp_name"])}
    
    def get_exp_name_by_mask(mask):
        bits = [int((mask >> i) & 1) for i in range(10)]
        return f"exp_" + "".join(map(str, bits))

    total = 0
    good = 0
    good_exps = set()
    n_labels_to_good_exps = defaultdict(set)
    for mask in range(2 ** 10):
        exp_name = get_exp_name_by_mask(mask)
        if exp_name not in exp_name_to_f1:
            continue
        f1 = exp_name_to_f1[exp_name]
        n_labels = 0
        for i in range(10):
            if (1 << i) & mask:
                n_labels += 1
        for i in range(10):
            if (1 << i) & mask:
                continue
            next_mask = mask | (1 << i)
            next_exp_name = get_exp_name_by_mask(next_mask)
            if next_exp_name not in exp_name_to_f1:
                continue
            next_f1 = exp_name_to_f1[next_exp_name]
            
            total += 1
            if f1 < next_f1:
                good += 1
                print(f"{exp_name}[{f1}] -> {next_exp_name}[{next_f1}]")
                good_exps.add(exp_name)
                n_labels_to_good_exps[n_labels].add(exp_name)
    
    print(f"{good} / {total} = {good / total}")
    print(f"{len(good_exps)} / 1013 = {len(good_exps) / 1013}")
    for n_labels in sorted(n_labels_to_good_exps.keys()):
        exps = n_labels_to_good_exps[n_labels]
        print(f"{n_labels} -> {len(exps)} / {comb(10, n_labels)} = {len(exps) / comb(10, n_labels)}")


def main(args):
    data_dict = retrieve_metrics_dict(args.exps_root_dir_path)
    # save_boxplot(data_dict, os.path.join(args.report_dir_path, "f1_score_distr.png"))
    # save_low_median_high_plot(data_dict, os.path.join(args.report_dir_path, "low_median_high.png"))
    # calc_top_k_accuracy(os.path.join(args.exps_root_dir_path, "n_labels_10", "exp_1111111111"), k=3)
    # find_best_top_2_accuracy_among_splits(args.exps_root_dir_path)
    find_monotonous_cases(args.exps_root_dir_path)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
