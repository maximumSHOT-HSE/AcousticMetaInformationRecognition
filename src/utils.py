from copy import deepcopy
from omegaconf.listconfig import ListConfig
import torch
import torch.nn as nn
from time import time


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


def load_state_dict(model, ckpt_path, prefix: str = "", verbose: bool = True):
    
    if verbose:
        print("=" * 100)
        print("FROM")
        for k, v in torch.load(ckpt_path, map_location="cuda" if torch.cuda.is_available() else "cpu")["state_dict"].items():
            print(k, v.shape)
        print("=" * 100)
        print("TO")
        for k, v in model.state_dict().items():
            print(k, v.shape)

        print("=" * 100)
    
    new_state_dict = model.state_dict()
    for k, v in torch.load(ckpt_path, map_location="cuda" if torch.cuda.is_available() else "cpu")["state_dict"].items():
        if k.startswith(prefix):
            nk = k[len(prefix):]
            if v.shape == new_state_dict[nk].shape:
                new_state_dict[nk] = v
                if verbose:
                    print(f"Loaded weight: {k}")
    model.load_state_dict(new_state_dict)


def measure_time(func):
    def wrapper(*args, **kwargs):
        info = ""
        cs = ["word_id", "features_length"]
        for arg in args:
            for c in cs:
                if isinstance(arg, dict) and c in arg:
                    info = info + f";{c} = {arg[c].tolist()}"
                    
        for arg_name, arg_value in kwargs.items():
            if isinstance(arg_value, dict) and c in arg_value:
                info = info + f";{c} = {arg_value[c].tolist()}"

        st = time()
        res = func(*args, **kwargs)
        en = time()
        print(f"Function {func} {func.__name__!r} exec time = {round(en - st, 4)} seconds (info = {info})")
        return res
    
    return wrapper
