from copy import deepcopy
from omegaconf.listconfig import ListConfig
import torch.nn as nn


def load_class_by_path(path):
    pieces = path.split(".")
    module_path = ".".join(pieces[:-1])
    class_name = pieces[-1]
    return getattr(__import__(module_path, fromlist=[class_name]), class_name)


def load_class_by_config(config):
    return load_class_by_path(config.class_name)(config)


def load_class_by_args(config, add_args={}):
    args = {k: v for k, v in config.items() if k != "class_name"}
    for k, v in add_args.items():
        args[k] = v
    return load_class_by_path(config.class_name)(**args)


def ovveride_key(cfg, key, value):
    path = key.split(".")
    if len(path) == 1:
        if isinstance(cfg[path[0]], ListConfig):
            t = type(cfg[path[0]][0])
            cfg[path[0]] = [t(x) for x in value[1:-1].split(",")]
        elif isinstance(cfg[path[0]], bool):
            cfg[path[0]] = value == "true"
        else:
            cfg[path[0]] = type(cfg[path[0]])(value)
    else:
        cfg[path[0]] = ovveride_key(cfg[path[0]], ".".join(path[1:]), value)
    return cfg


def override_config(cfg, overrides: dict):
    for k, v in overrides.items():
        cfg = ovveride_key(cfg, k, v)
    return cfg


def calculate_number_of_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
