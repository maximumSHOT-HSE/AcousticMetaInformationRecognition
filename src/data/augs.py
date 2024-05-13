import torch
from torch.distributions.beta import Beta  


def mixup(data, shuffle_segment):
    batch_size = data[0].shape[0]

    if shuffle_segment is not None:
        l, r = shuffle_segment
        mask = torch.zeros(batch_size, dtype=bool)
        mask[l: r] = True
        
        result = mixup([d[mask] if d is not None else None for d in data], shuffle_segment=None)
        
        for i in range(len(data)):
            if data[i] is not None:
                data[i][mask] = result[i]

        return data

    perm = torch.randperm(batch_size)
    lambda_coef = Beta(torch.full((batch_size, 1, 1), 0.2), torch.full((batch_size, 1, 1), 0.2)).sample().to(data[0].device)

    for i in range(len(data)):
        if data[i] is not None:
            data[i] = lambda_coef * data[i] + (1 - lambda_coef) * data[i][perm]

    return data
