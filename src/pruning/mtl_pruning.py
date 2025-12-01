import torch
import torch.nn as nn
from omegaconf import OmegaConf
from copy import deepcopy
import argparse
from hydra.utils import instantiate
from src.utils import load_state_dict
import numpy as np
from collections import Counter


class MTLModulePruningMethod:

    _tensor_name: str

    def __call__(self, module, inputs):
        setattr(module, self._tensor_name, self.apply_mask(module))

    def apply_mask(self, module):
        assert self._tensor_name is not None, f"Module {module} has to be pruned"
        orig = getattr(module, self._tensor_name + "_orig")

        mask_attr_name = f"{self._tensor_name}_mask_{orig.task_id}"
        if hasattr(module, mask_attr_name):
            mask = getattr(module, mask_attr_name)
        else:
            mask = torch.ones_like(orig)

        pruned_tensor = mask.to(dtype=orig.dtype) * orig
        return pruned_tensor

    @classmethod
    def apply(cls, module, name, n_tasks, *args, **kwargs):

        assert any(
            hasattr(module, f"{name}_mask_{task_id}")
            for task_id in range(n_tasks)
        ), f"{module} {name} {n_tasks}"

        def _get_composite_method(cls, module, name, *args, **kwargs):
            method = cls(*args, **kwargs)
            method._tensor_name = name
            return method

        method = _get_composite_method(cls, module, name, *args, **kwargs)

        orig = getattr(module, name)

        module.register_parameter(name + "_orig", orig)
        del module._parameters[name]

        setattr(module, name, method.apply_mask(module))
        module.register_forward_pre_hook(method)

        return method


def load_net(cfg):
    net = instantiate(cfg.model.net)
    if cfg.model.net_ckpt_path is not None:
        load_state_dict(net, cfg.model.net_ckpt_path, "net.")
    return net


def rename_layer_id(state_dict, l_was, l_will):
    return {
        k \
            .replace(f"{l_was}.", f"{l_will}.") \
            .replace(f"conv{l_was}.", f"conv{l_will}.") \
            .replace(f"batchnorm{l_was}.", f"batchnorm{l_will}."): v
        for k, v in state_dict.items()
    }


def init_mtl_model_from_st_model(mtl_model, st_model, task_id):  
    l1 = len(mtl_model.common.cnn)
    t1 = l1 + len(mtl_model.task_specific[task_id].cnn.cnn)
    l2 = len(st_model.common.cnn)
    t2 = l2 + len(st_model.task_specific[0].cnn.cnn)
    assert t1 == t2
    tot = t1
    lcp = min(l1, l2)

    for i in range(l1):
        if i < l2:
            mtl_model.common.cnn[i].load_state_dict(st_model.common.cnn[i].state_dict(), strict=False)
        else:
            mtl_model.common.cnn[i].load_state_dict(rename_layer_id(st_model.task_specific[0].cnn.cnn[i - l2].state_dict(), i - l2, i), strict=False)

    for i in range(l1, tot):
        if i < l2:
            mtl_model.task_specific[task_id].cnn.cnn[i - l1].load_state_dict(rename_layer_id(st_model.common.cnn[i].state_dict(), i, i - l1), strict=False)
        else:
            mtl_model.task_specific[task_id].cnn.cnn[i - l1].load_state_dict(rename_layer_id(st_model.task_specific[0].cnn.cnn[i - l2].state_dict(), i - l2, i - l1), strict=False)
    
    if mtl_model.task_specific[task_id].attn_fc is not None:        
        mtl_model.task_specific[task_id].attn_fc.load_state_dict(st_model.task_specific[0].attn_fc.state_dict(), strict=False)
    else:
        mtl_model.common.attn_fc.load_state_dict(st_model.task_specific[0].attn_fc.state_dict(), strict=False)

    mtl_model.task_specific[task_id].fc.load_state_dict(st_model.task_specific[0].fc.state_dict(), strict=False)


def print_params(model):
    print("=" * 100)
    print("PARAMS")
    for name, param in model.named_parameters():
        print(name, "\t", param.mean())
    
    print("BUFFERS")
    for name, buf in model.named_buffers():
        print(name)
        print(buf)


class LT4RECPruner:
    
    def __init__(self, st_cfgs_paths, module_pruner, attr_names, st_amount):
        self.st_cfgs = [OmegaConf.load(st_config) for st_config in st_cfgs_paths]
        self.st_nets = [load_net(st_cfg) for st_cfg in self.st_cfgs]
        self.module_pruner = module_pruner
        self.attr_names = attr_names
        self.st_amount = st_amount

        for st_net in self.st_nets:
            st_net.eval()

    def __call__(self, mtl_net):
        print("DEBUG_1")
        print_params(mtl_net)
        src_state_dict = deepcopy(mtl_net.state_dict())
        self.validate_init_mtl_from_st(deepcopy(mtl_net))
        
        with torch.no_grad():
            for task_id, st_net in enumerate(self.st_nets):
                init_mtl_model_from_st_model(mtl_net, st_net, task_id)
                self.initialize_pruning_mask(mtl_net, amount=self.st_amount, task_id=task_id)
                print("-" * 100)

        mtl_net.load_state_dict(src_state_dict, strict=False)
    
        print("DEBUG_2")
        print_params(mtl_net)
        
        n_tasks = len(self.st_nets)
        for name, module, attr_name in self.yield_name_module_attr(mtl_net):
            self.module_pruner.__class__.apply(module, attr_name, n_tasks)

        print("DEBUG_3")
        print_params(mtl_net)
        
        S_mask = Counter()
        sum_active_mask = 0
        sum_common_mask = 0
        for k, v in mtl_net.state_dict().items():
            if "_mask_" in k:
                task_id = int(k[-1])
                S_mask[task_id] += v.sum().item()
                
            if k.endswith("_mask_0"):
                mask_and = v
                for task_id in range(n_tasks):
                    nk = f"{k[:-1]}{task_id}"
                    if nk in mtl_net.state_dict():
                        mask_and = torch.stack([mask_and, mtl_net.state_dict()[nk]]).min(dim=0).values
                    else:
                        mask_and[:] = 0

                sum_common_mask += mask_and.sum().item()
        
        sum_active_mask = sum(S_mask.values()) - (n_tasks - 1) * sum_common_mask
        
        print(S_mask)
        print(f"sum_active_mask = {sum_active_mask}")
        print(f"sum_common_mask = {sum_common_mask}")
        
        return mtl_net

    def validate_init_mtl_from_st(self, mtl_net):
        mtl_net.eval()
        x = torch.randn((16, 1, 101, 64))
        with torch.no_grad():
            for task_id, st_net in enumerate(self.st_nets):
                init_mtl_model_from_st_model(mtl_net, st_net, task_id)
                mtl_y = mtl_net(task_id=task_id, x=x)
                st_y = st_net(task_id=0, x=x)
                print(f"error for task_id={task_id} is equal to = {abs(mtl_y - st_y).max()}")
                assert abs(mtl_y - st_y).max() < 1e-9

    def yield_name_module_attr(self, mtl_net, task_id=None):
        for name, module in mtl_net.named_modules():
            for attr_name in self.attr_names:
                if self.filter_module(name, module, attr_name, task_id):
                    yield (name, module, attr_name)

    def filter_module(self, name, module, attr_name, task_id=None):
        if isinstance(module, nn.BatchNorm2d):
            return False

        if task_id is not None and "common" not in name and f"task_specific.{task_id}." not in name:
            return False
        
        if not hasattr(module, attr_name):
            return False
        
        return True
    
    def initialize_pruning_mask(self, mtl_net, amount, task_id):
        total_params = sum(p.numel() for p in mtl_net.parameters())
        all_weights_abs = []
        
        for name, module, attr_name in self.yield_name_module_attr(mtl_net, task_id):
            all_weights_abs.append(abs(getattr(module.cpu(), attr_name).reshape(-1).numpy()))
        
        all_weights_abs = np.concatenate(all_weights_abs)
        print(f"LEN OF all_weights_abs = {len(all_weights_abs)}")
        print(f"task_id = {task_id}")
        sep = np.percentile(all_weights_abs, amount * 100)
        print(f"sep = {sep}")

        sum_mask = 0
        for name, module, attr_name in self.yield_name_module_attr(mtl_net, task_id):
            t = abs(getattr(module, attr_name))
            t_mask = (t >= sep).to(t)
            module.register_buffer(f"{attr_name}_mask_{task_id}", t_mask)
            sum_mask += t_mask.sum()
        
        print(f"sum_mask = {sum_mask}")


class ConventionalPruning:

    def __init__(self, mtl_cfg_path, module_pruner, attr_names, st_amount, use_init_weights: bool = False):
        self.mtl_cfg = OmegaConf.load(mtl_cfg_path)
        self.mtl_net = load_net(self.mtl_cfg)
        self.module_pruner = module_pruner
        self.attr_names = attr_names
        self.st_amount = st_amount
        self.use_init_weights = use_init_weights

        self.mtl_net.eval()

    def __call__(self, mtl_net):
        src_state_dict = deepcopy(mtl_net.state_dict())
        
        mtl_net.load_state_dict(self.mtl_net.state_dict())
        n_tasks = len(self.mtl_net.task_specific)
        with torch.no_grad():
            self.initialize_pruning_mask(mtl_net, amount=self.st_amount, n_tasks=n_tasks)

        for name, module, attr_name in self.yield_name_module_attr(mtl_net):
            self.module_pruner.__class__.apply(module, attr_name, n_tasks)

        if self.use_init_weights:
            print(f"RESTORE INIT WEIGHTS AFTER CONVENTIONAL PRUNING")
            mtl_net.load_state_dict(src_state_dict, strict=False)

        return mtl_net

    def yield_name_module_attr(self, mtl_net):
        for name, module in mtl_net.named_modules():
            for attr_name in self.attr_names:
                if self.filter_module(name, module, attr_name):
                    yield (name, module, attr_name)

    def filter_module(self, name, module, attr_name):
        if isinstance(module, nn.BatchNorm2d):
            return False

        if not hasattr(module, attr_name):
            return False
        
        return True

    def initialize_pruning_mask(self, mtl_net, amount, n_tasks):
        all_weights_abs = []
        for name, module, attr_name in self.yield_name_module_attr(mtl_net):
            all_weights_abs.append(abs(getattr(module.cpu(), attr_name).reshape(-1).numpy()))
        
        all_weights_abs = np.concatenate(all_weights_abs)
        print(f"LEN OF all_weights_abs = {len(all_weights_abs)}")
        sep = np.percentile(all_weights_abs, amount * 100)
        print(f"sep = {sep}")

        sum_mask = 0
        for name, module, attr_name in self.yield_name_module_attr(mtl_net):
            t = abs(getattr(module, attr_name))
            t_mask = (t >= sep).to(t)
            for task_id in range(n_tasks):
                module.register_buffer(f"{attr_name}_mask_{task_id}", t_mask)
            
            sum_mask += t_mask.sum().item()

        print(f"sum_mask = {sum_mask}")


class PrefixSharingPruner:

    def __init__(self, st_cfgs_paths, module_pruner, attr_names, common_layers, overlap):
        self.st_cfgs = [OmegaConf.load(st_config) for st_config in st_cfgs_paths]
        self.st_nets = [load_net(st_cfg) for st_cfg in self.st_cfgs]
        self.module_pruner = module_pruner
        self.attr_names = attr_names
        self.common_layers = common_layers
        self.overlap = overlap

        for st_net in self.st_nets:
            st_net.eval()

    def __call__(self, mtl_net):
        self.validate_init_mtl_from_st(deepcopy(mtl_net))

        mtl_nets = []
        with torch.no_grad():
            for task_id, st_net in enumerate(self.st_nets):
                tmp_mtl_net = deepcopy(mtl_net)
                init_mtl_model_from_st_model(tmp_mtl_net, st_net, task_id)
                mtl_nets.append(tmp_mtl_net)

        n_tasks = len(self.st_nets)
        
        with torch.no_grad():
            self.initialize_pruning_mask(mtl_net, mtl_nets, n_tasks, self.common_layers, self.overlap)

        for name, module, attr_name in self.yield_name_module_attr(mtl_net):
            self.module_pruner.__class__.apply(module, attr_name, n_tasks)

        S_mask = Counter()
        for k, v in mtl_net.state_dict().items():
            if "_mask_" in k:
                task_id = int(k[-1])
                S_mask[task_id] += v.sum().item()
        
        print(S_mask)
        
        return mtl_net

    def validate_init_mtl_from_st(self, mtl_net):
        mtl_net.eval()
        x = torch.randn((16, 1, 101, 64))
        with torch.no_grad():
            for task_id, st_net in enumerate(self.st_nets):
                init_mtl_model_from_st_model(mtl_net, st_net, task_id)
                mtl_y = mtl_net(task_id=task_id, x=x)
                st_y = st_net(task_id=0, x=x)
                print(f"error for task_id={task_id} is equal to = {abs(mtl_y - st_y).max()}")
                assert abs(mtl_y - st_y).max() < 1e-9

    def yield_name_module_attr(self, mtl_net):
        for name, module in mtl_net.named_modules():
            for attr_name in self.attr_names:
                if self.filter_module(name, module, attr_name):
                    yield (name, module, attr_name)

    def filter_module(self, name, module, attr_name):
        if isinstance(module, nn.BatchNorm2d):
            return False

        if "common" not in name:
            return False
        
        if not hasattr(module, attr_name):
            return False
        
        return True
    
    def initialize_pruning_mask(self, mtl_net, mtl_nets, n_tasks, common_layers, overlap):
        total_params = sum(p.numel() for p in mtl_net.parameters())
        all_weights_abs = []
        
        n_common = 0
        ts_min_weights = []
        sep_modules = []
        for name, module, attr_name in self.yield_name_module_attr(mtl_net):
            t = getattr(module, attr_name)
            if any(f".{l}." in name for l in range(common_layers)):
                print(name, "-> COMMON")
                t_mask = torch.ones_like(t)
                n_common += t_mask.sum().item()
                for task_id in range(n_tasks):
                    module.register_buffer(f"{attr_name}_mask_{task_id}", t_mask)
            else:
                sep_modules.append((name, module, attr_name))
                print(name, "-> SPECIFIC")
                ts = torch.stack([mtl_nets[task_id].state_dict()[f"{name}.{attr_name}"] for task_id in range(n_tasks)])
                ts_min = abs(ts).min(dim=0).values
                ts_min_weights.append(ts_min.detach().cpu().numpy().reshape(-1))

        ts_min_weights = np.concatenate(ts_min_weights)
        sep = np.percentile(ts_min_weights, 100 * (1 - overlap))
        
        for name, module, attr_name in sep_modules:
            t = getattr(module, attr_name)
            ts = torch.stack([mtl_nets[task_id].state_dict()[f"{name}.{attr_name}"] for task_id in range(n_tasks)])
            ts_min = abs(ts).min(dim=0).values
            t_mask_share = (ts_min > sep).to(t)
            ts_ids = abs(ts).argmax(dim=0)
            for task_id in range(n_tasks):
                t_mask = (ts_ids == task_id).to(t)
                t_mask = torch.stack([t_mask_share, t_mask]).max(dim=0).values  # OR
                module.register_buffer(f"{attr_name}_mask_{task_id}", t_mask)

        S_mask = Counter()
        for k, v in mtl_net.state_dict().items():
            if "_mask_" in k:
                task_id = int(k[-1])
                S_mask[task_id] += v.sum().item()
        
        print(S_mask)
        print(f"n_common = {n_common}")

        return mtl_net


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    model = instantiate(cfg.model)
    torch.save({"state_dict": model.state_dict()}, "tmp.ckpt")
