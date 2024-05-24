import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
from src.utils import calculate_number_of_parameters


class GLU(nn.Module):
    def __init__(self, input_num):
        super(GLU, self).__init__()
        self.sigmoid = nn.Sigmoid()
        self.linear = nn.Linear(input_num, input_num)

    def forward(self, x):
        lin = self.linear(x.permute(0, 2, 3, 1))
        lin = lin.permute(0, 3, 1, 2)
        sig = self.sigmoid(x)
        res = lin * sig
        return res


class ContextGating(nn.Module):
    def __init__(self, input_num):
        super(ContextGating, self).__init__()
        self.sigmoid = nn.Sigmoid()
        self.linear = nn.Linear(input_num, input_num)

    def forward(self, x):
        lin = self.linear(x.permute(0, 2, 3, 1))
        lin = lin.permute(0, 3, 1, 2)
        sig = self.sigmoid(lin)
        res = x * sig
        return res


class CNN(nn.Module):
    def __init__(
        self,
        n_in_channel,
        activation="Relu",
        conv_dropout=0,
        kernel_size=[3, 3, 3],
        nb_filters=[64, 64, 64],
        pooling=[(1, 4), (1, 4), (1, 4)],
        normalization="batch",
    ):
        super(CNN, self).__init__()

        pooling = [(x[0], x[1]) for x in pooling]

        self.nb_filters = nb_filters
        cnn = nn.Sequential()

        def conv(i, normalization="batch", dropout=None, activ="relu"):
            nIn = n_in_channel if i == 0 else nb_filters[i - 1]
            nOut = nb_filters[i]
            cnn.add_module(
                "conv{0}".format(i),
                nn.Conv2d(nIn, nOut, kernel_size[i], 1, 1),
            )
            if normalization == "batch":
                cnn.add_module(
                    "batchnorm{0}".format(i),
                    nn.BatchNorm2d(nOut, eps=0.001, momentum=0.99),
                )
            elif normalization == "layer":
                cnn.add_module("layernorm{0}".format(i), nn.GroupNorm(1, nOut))

            if activ.lower() == "leakyrelu":
                cnn.add_module("relu{0}".format(i), nn.LeakyReLU(0.2))
            elif activ.lower() == "relu":
                cnn.add_module("relu{0}".format(i), nn.ReLU())
            elif activ.lower() == "glu":
                cnn.add_module("glu{0}".format(i), GLU(nOut))
            elif activ.lower() == "cg":
                cnn.add_module("cg{0}".format(i), ContextGating(nOut))

            if dropout is not None:
                cnn.add_module("dropout{0}".format(i), nn.Dropout(dropout))

        # 128x862x64
        for i in range(len(nb_filters)):
            conv(i, normalization=normalization, dropout=conv_dropout, activ=activation)
            cnn.add_module(
                "pooling{0}".format(i), nn.AvgPool2d(pooling[i])
            )  # bs x tframe x mels

        self.cnn = cnn

    def forward(self, x):
        """
        Forward step of the CNN module

        Args:
            x (Tensor): input batch of size (batch_size, n_channels, n_frames, n_freq)

        Returns:
            Tensor: batch embedded
        """
        # conv features
        x = self.cnn(x)
        return x
    
    def describe_size(self, name: str = "cnn", tab: str = "", total_params: int = None):
        n_params = calculate_number_of_parameters(self)
        if total_params is None:
            total_params = n_params
        print(f"{tab}{name} params : {n_params} | {round(100 * n_params / total_params, 2)}%")
        for i, b in enumerate(self.cnn):
            print(f"{tab}  {name}.block[{i}] params : {calculate_number_of_parameters(b)} | "
                  f"{round(100 * calculate_number_of_parameters(b) / total_params, 2)}%")


class CRNN(nn.Module):

    def __init__(
        self,
        use_embeddings: bool = False,
        use_log_mel_spec_derivative_over_time: bool = False,
        channels: List[int] = None,
        kernel_size: List[int] = None,
        avg_kernel_size: List[List[int]] = None
    ):
        super().__init__()
        
        self.use_embeddings = use_embeddings
        self.use_log_mel_spec_derivative_over_time = use_log_mel_spec_derivative_over_time

        self.cnn = CNN(
            n_in_channel=channels[0],
            activation="Relu",
            conv_dropout=0,
            kernel_size=kernel_size,
            nb_filters=channels[1:],
            pooling=avg_kernel_size,
            normalization="batch"
        )

        if self.use_log_mel_spec_derivative_over_time:
            self.pool_after_blocks = nn.AvgPool2d(kernel_size=(1, 2))
        
        if self.use_embeddings:
            self.proj = nn.Linear(768 + channels[-1], channels[-1])

        self.rnn = nn.GRU(input_size=channels[-1], hidden_size=channels[-1], num_layers=2, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(nn.Linear(2 * channels[-1], 10), nn.Sigmoid())

        self.attn_fc = nn.Sequential(nn.Linear(2 * channels[-1], 10), nn.Softmax(dim=1))  # 1 is the time axis

    def forward(self, log_mel_spec: torch.tensor, lens: torch.tensor, embeddings: torch.tensor = None) -> torch.tensor:
        """
        log_mel_spec: tensor of shape [batch_size, n_mels, T]
        lens: tensor of shape [batch_size] contains number of frames for each of the 
              given mel-spectrogram 
        embedding: [batch_size, F, T]
        """
        
        if self.use_log_mel_spec_derivative_over_time:
            log_mel_spec_dt = log_mel_spec[:, :, 1:] - log_mel_spec[:, :, :-1]  # [batch_size, n_mels, T - 1]
            log_mel_spec_dt = torch.cat(
                (
                    log_mel_spec_dt,
                    log_mel_spec_dt[:, :, :1]
                ),
                dim=2
            )  # [batch_size, n_mels, T]
            log_mel_spec = torch.cat((log_mel_spec, log_mel_spec_dt), dim=1)  # [batch_size, n_mels * 2, T]

        x = log_mel_spec.unsqueeze(dim=1)  # [batch_size, 1, n_mels, T]
        x = torch.transpose(x, 2, 3)  # [batch_size, 1, T, n_mels]

        x = self.cnn(x)

        if self.use_log_mel_spec_derivative_over_time:
            x = self.pool_after_blocks(x)

        x = x.squeeze(dim=-1)  # [batch_size, C, T]
        x = torch.transpose(x, 1, 2)  # [batch_size, T, emb_dim]

        if self.use_embeddings:
            embeddings = F.interpolate(embeddings, size=x.shape[1], mode="nearest")  # [batch_size, F, T]
            embeddings = torch.transpose(embeddings, 1, 2)  # [batch_size, T, F]
            x = torch.cat((x, embeddings), dim=2)  # [batch_size, T, F + emb_dim]
            x = self.proj(x)  # [batch_size, T, emb_dim]

        x = self.rnn(x)[0]
        x = F.dropout(x, p=0.5)  # [batch_size, T, F]

        strong_pred = self.fc(x)  # [batch_size, T, n_labels]
        strong_pred = torch.permute(strong_pred, (0, 2, 1))  # [batch_size, n_labels, T]
        
        # self attention for weak predictions
        attn = self.attn_fc(x)  # [batch_size, T, n_labels]
        attn = torch.permute(attn, (0, 2, 1))  # [batch_size, n_labels, T]
        weak_pred = (strong_pred * attn).sum(dim=2)  # [batch_size, n_labels]

        strong_pred = torch.clamp(strong_pred, min=0, max=1)
        weak_pred = torch.clamp(weak_pred, min=0, max=1)

        return strong_pred, weak_pred
    
    def describe_size(self, name: str = "crnn", tab: str = "", total_params: int = None):
        n_params = calculate_number_of_parameters(self)
        if total_params is None:
            total_params = n_params
        print(f"{tab}{name} params : {n_params} | {round(100 * n_params / total_params, 2)}%")
        self.cnn.describe_size(name + ".cnn", tab + "  ", total_params)
        print(f"{tab}  {name}.rnn params : {calculate_number_of_parameters(self.rnn)} | "
              f"{round(100 * calculate_number_of_parameters(self.rnn) / total_params, 2)}%")
        print(f"{tab}  {name}.fc params : {calculate_number_of_parameters(self.fc)} | "
              f"{round(100 * calculate_number_of_parameters(self.fc) / total_params, 2)}%")
        print(f"{tab}  {name}.attn_fc params : {calculate_number_of_parameters(self.attn_fc)} | "
              f"{round(100 * calculate_number_of_parameters(self.attn_fc) / total_params, 2)}%")


if __name__ == "__main__":
    net = CRNN(
        use_embeddings=False,
        use_log_mel_spec_derivative_over_time=False,
        channels=[1, 16, 32, 64, 128, 128, 128, 128],
        kernel_size=[3, 3, 3, 3, 3, 3, 3],
        avg_kernel_size=[[2, 2], [2, 2], [1, 2], [1, 2], [1, 2], [1, 2], [1, 2]]
    )
    log_mel_specs = torch.randn((48, 128, 1001))
    lens = torch.full((48,), 1001)
    strong, weak = net(log_mel_specs, lens)
    print(strong.shape, weak.shape)
