#!/usr/bin/env python3
"""Resource comparison of ASC+SED / GC+AC+SCR groups (no training).

ASC/SED counts: Dissertation/research/method2_experiments.tex.
GC/AC/SCR counts: current CNN configurations, 100 x 64 features (~1 s).
Parameter counts use the published 30k active weights for MTL-LTH.
MAC counts retain dense execution of the pruned architecture: no savings
from skipping zero weights are assumed. No weight-file sizes are estimated.
"""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def cnn_cost(config, time=100, freq=64):
    """Conv/attention/linear MACs, with one evaluation of shared features."""
    net = yaml.safe_load((ROOT / config).read_text())["model"]["net"]
    params = macs = 0

    def cnn(channels, kernels, pools, tt, ff, normalization="layer"):
        nonlocal params, macs
        for ci, co, kernel, pool in zip(channels, channels[1:], kernels, pools):
            assert kernel == 3, "This calculation assumes the CNN's padding=1."
            params += ci * co * kernel**2 + co
            if normalization in ("batch", "layer"):
                params += 2 * co
            macs += tt * ff * ci * co * kernel**2
            tt //= pool[0]
            ff //= pool[1]
        return tt, ff

    common = net["common"]
    time, freq = cnn(
        [common["n_in_channel"]] + common["nb_filters"],
        common["kernel_size"], common["pooling"], time, freq,
        common.get("normalization", "layer"),
    )
    for head in net["task_specific"]["modules"]:
        assert "rnn_hidden_size" not in head, "Only CNNClassifier is supported."
        tt, ff = time, freq
        for pt, pf in head.get("pooling", []):
            tt //= pt
            ff //= pf
        tt, ff = cnn(head["channels"], head["kernel_size"],
                     head["avg_kernel_size"], tt, ff,
                     head.get("normalization", "layer"))
        dim, labels = head["channels"][-1], head["n_labels"]
        params += dim * labels + labels
        macs += dim * labels
        if head.get("use_attn", True):
            params += dim * dim + dim
            macs += tt * dim * dim
    return {"config": config, "dense_parameters": params, "macs": macs}


def main():
    st = [
        cnn_cost("src/configs/train_configs/bio/gender_cnn.30k.yaml"),
        cnn_cost("src/configs/train_configs/bio/age_cnn.30k.yaml"),
        cnn_cost("src/configs/train_configs/cmd/cmd_cnn.30k.yaml"),
    ]
    mtl = cnn_cost("src/configs/train_configs/mtl/30k/c4l/gender_age_cmd.yaml")
    # Published 2023 single-task baselines and the CMT model in chapter 4.
    baseline_params = 65_000 + 1_000_000 + sum(x["dense_parameters"] for x in st)
    baseline_macs = 29_000_000 + 93_000_000 + sum(x["macs"] for x in st)
    mtl_active_params = 30_000  # Published c4 MTL-LTH model, table tab:pruning.
    grouped_params = 633_500 + mtl_active_params
    grouped_macs = 43_200_000 + mtl["macs"]
    result = {
        "scope": "Calculation from the original per-group experiments, not a new five-task run.",
        "quality_references": {
            "asc": {"metric": "accuracy", "baseline": 42.90, "cmt": 42.30},
            "sed": {"metric": "event_F1", "baseline": 43.30, "cmt": 39.96},
            "gc_ac_scr": {
                "baseline_accuracy_percent": {"gc": 96.2, "ac": 67.2, "scr": 94.5},
                "mtl_lth_accuracy_percent": {"gc": 95.7, "ac": 66.3, "scr": 93.3},
                "metric_source": "Individual MTL-LTH metrics supplied by the author on 2026-11-03.",
            },
        },
        "input_for_cnn_group": [100, 64],
        "macs_scope": "Conv, attention linear maps and output linear maps; feature extraction, normalisation, activation and pooling excluded.",
        "active_parameter_source": "Published c4 MTL-LTH result: 30 thousand active parameters (tab:pruning).",
        "skip_zero_macs_assumed": False,
        "single_task_cnn_models": st,
        "three_task_dense_model": mtl,
        "baseline": {"active_parameters": baseline_params,
                     "macs_per_second": baseline_macs},
        "grouped": {"active_parameters": grouped_params,
                    "three_task_active_parameters": mtl_active_params,
                    "macs_per_second": grouped_macs},
        "active_parameter_reduction_percent": 100 * (1 - grouped_params / baseline_params),
        "macs_reduction_percent": 100 * (1 - grouped_macs / baseline_macs),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
