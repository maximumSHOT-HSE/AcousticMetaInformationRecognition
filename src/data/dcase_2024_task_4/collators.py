from typing import List
import torch


def pad_to_max_len_collate_fn(samples: List[torch.tensor]):
    """
    samples: list of tensors of shape [n_mels, time]
    """
    max_time = max([x.shape[1] for x in samples])
    lens = torch.tensor([x.shape[1] for x in samples], dtype=torch.long)
    return torch.stack([torch.cat((x, torch.zeros(x.shape[0], max_time - x.shape[1])), dim=1) for x in samples]), lens
