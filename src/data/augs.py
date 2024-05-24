import torch
from torch.distributions.beta import Beta  


def mixup(data, coef):
    batch_size = data[0].shape[0]

    perm = torch.randperm(batch_size)
    lambda_coef = Beta(torch.full((batch_size, 1, 1), coef), torch.full((batch_size, 1, 1), coef)).sample().to(data[0].device)

    for i in range(len(data)):
        if data[i] is not None:
            data[i] = lambda_coef * data[i] + (1 - lambda_coef) * data[i][perm]

    return data
