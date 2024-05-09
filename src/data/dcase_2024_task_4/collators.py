from typing import Any, Dict, List, Tuple
import torch


def collate_tensor_with_pad_to_max_len(samples: List[torch.tensor]):
    # samples: [?, T]
    max_time = max(s.shape[1] for s in samples)
    return torch.stack([torch.cat((x, torch.zeros(x.shape[0], max_time - x.shape[1])), dim=1) for x in samples])


def pad_to_max_len_collate_fn(samples: List[Dict[str, Tuple[Any, int]]]):
    """
    samples: list of dicts {key -> pair(value, flag=need to pad or not)}
    """
    collated_batch = {}
    for k in samples[0].keys():
        need_to_pad = samples[0][k][1]
        if need_to_pad:
            collated_values = collate_tensor_with_pad_to_max_len([s[k][0] for s in samples])
        else:
            collated_values = torch.tensor([s[k][0] for s in samples])
        collated_batch[k] = collated_values
    return collated_batch
