from typing import Any, Dict, List, Tuple
import torch
from enum import Enum


def collate_tensor_with_pad_to_max_len(samples: List[torch.tensor]):
    max_time = max(s.shape[1] for s in samples)
    return torch.stack([torch.cat((x, torch.zeros(x.shape[0], max_time - x.shape[1])), dim=1) for x in samples])


class COLLATE_TYPE(Enum):
    TORCH_NO_PAD = 0
    TORCH_PAD = 1
    LIST_NO_PAD = 2
    
    @classmethod
    def need_to_pad(cls, collate_type):
        return collate_type in [
            COLLATE_TYPE.TORCH_PAD
        ]


def pad_to_max_len_collate_fn(samples: List[Dict[str, Tuple[Any, int]]]):
    """
    samples: list of dicts {key -> pair(value, flag=need to pad or not)}
    """
    columns = set()
    for s in samples:
        columns |= set(s.keys())
    collated_batch = {k: [None] * len(samples) for k in columns}
    dataset_ids_list = [s["dataset_id"][0] for s in samples]
    dataset_ids = set(dataset_ids_list)

    for ds_id in dataset_ids:
        indices = [i for i, x in enumerate(dataset_ids_list) if x == ds_id]

        for k in columns:
            if k not in samples[indices[0]]:
                continue

            collate_type = samples[indices[0]][k][1]

            samples_k = [samples[i][k][0] if k in samples[i] else None for i in indices]
            if any(x is None for x in samples_k):
                collated_values = samples_k
            else:
                if COLLATE_TYPE.need_to_pad(collate_type):
                    collated_values = collate_tensor_with_pad_to_max_len(samples_k)
                else:
                    if collate_type == COLLATE_TYPE.LIST_NO_PAD:
                        collated_values = samples_k
                    else:
                        collated_values = torch.tensor(samples_k)

            for j, i in enumerate(indices):
                collated_batch[k][i] = collated_values[j]
    return collated_batch 


class PadToMaxLenCollator:
    
    def __init__(self):
        super().__init__()
        
    def __call__(self, samples):
        return pad_to_max_len_collate_fn(samples)
