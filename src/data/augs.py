import torch
from torch.distributions.beta import Beta
import numpy as np 


def mixup(data, coef):
    batch_size = data[0].shape[0]

    if batch_size == 0:
        return data

    perm = torch.randperm(batch_size)
    lambda_coef = Beta(torch.full((batch_size,), coef), torch.full((batch_size,), coef)).sample().to(data[0].device)

    for i in range(len(data)):
        if data[i] is not None:
            tmp_coef = lambda_coef
            while len(tmp_coef.shape) < len(data[i].shape):
                tmp_coef = tmp_coef.unsqueeze(dim=-1)
            data[i] = tmp_coef * data[i] + (1 - tmp_coef) * data[i][perm]

    return data


def mixstyle(x, alpha=0.3, eps=1e-6):
    # [batch_size, n_mels, T]
    x = x.unsqueeze(dim=1)
    # [batch_size, 1, n_mels, T]
    
    batch_size = x.size(0)

    # changed from dim=[2,3] to dim=[1,3] - from channel-wise statistics to frequency-wise statistics
    f_mu = x.mean(dim=[1, 3], keepdim=True)
    f_var = x.var(dim=[1, 3], keepdim=True)

    f_sig = (f_var + eps).sqrt()  # compute instance standard deviation
    f_mu, f_sig = f_mu.detach(), f_sig.detach()  # block gradients
    x_normed = (x - f_mu) / f_sig  # normalize input
    lmda = Beta(alpha, alpha).sample((batch_size, 1, 1, 1)).to(x.device)  # sample instance-wise convex weights
    perm = torch.randperm(batch_size).to(x.device)  # generate shuffling indices
    f_mu_perm, f_sig_perm = f_mu[perm], f_sig[perm]  # shuffling
    mu_mix = f_mu * lmda + f_mu_perm * (1 - lmda)  # generate mixed mean
    sig_mix = f_sig * lmda + f_sig_perm * (1 - lmda)  # generate mixed standard deviation
    x = x_normed * sig_mix + mu_mix  # denormalize input using the mixed frequency statistics
    x = x.squeeze(dim=1)
    # [batch_size, n_mels, T]
    return x
