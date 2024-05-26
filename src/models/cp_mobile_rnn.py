from src.models.mel import AugmentMelSTFT
import torch.nn as nn
from src.utils import load_class_by_config
import torch
import torch.nn.functional as F


class CPMobileRNN(nn.Module):

    def __init__(
        self,
        subsampling,
        encoder,
        decoder
    ):
        super().__init__()
        self.subsampling = load_class_by_config(subsampling)
        self.encoder = load_class_by_config(encoder)
        self.decoder = load_class_by_config(decoder)

        self.train_steps = []
        self.validation_steps = []

    def forward(self, log_mel_spec, lens=None, embeddings=None):
        # log_mel_spec: [batch_size, n_mels, T_in]
        log_mel_spec = log_mel_spec.unsqueeze(dim=1)  # [batch_size, 1, n_mels, T_in]
        # print(log_mel_spec.shape)
        x = self.subsampling(log_mel_spec)
        x = self.encoder(x)  # [batch_size, C, F, T]
        # print("BEFORE RNN", x.shape)
        x = x.mean(dim=2)  # [batch_size, C, T]
        x = torch.transpose(x, 1, 2)  # [batch_size, T, C]
        x = self.decoder(x)
        return x
