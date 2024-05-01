from typing import List
import torch


def collate_tensor_with_pad_to_max_len(samples: List[torch.tensor]):
    # samples: [?, T]
    max_time = max([x.shape[1] for x in samples])
    lens = torch.tensor([x.shape[1] for x in samples], dtype=torch.long)
    return torch.stack([torch.cat((x, torch.zeros(x.shape[0], max_time - x.shape[1])), dim=1) for x in samples]), lens


def pad_to_max_len_collate_fn(samples: List[torch.tensor]):
    """
    samples: list of tensors of shape [n_mels, time]
    """
    features, lens = collate_tensor_with_pad_to_max_len([x[0] for x in samples])
    labels, lens = collate_tensor_with_pad_to_max_len([x[1] for x in samples])
    output = [features, lens, labels]
    if len(samples) > 0:
        for i in range(2, len(samples[0])):
            output.append([x[i] for x in samples])
    return tuple(output)
