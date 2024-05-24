import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
from src.utils import calculate_number_of_parameters


class GatedLinearUnit(nn.Module):
    """
    https://github.com/frednam93/FDY-SED/blob/main/utils/model.py#L8
    """

    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x):
        # x: [batch_size, C, T, F]
        lx = torch.permute(self.linear(torch.permute(x, (0, 2, 3, 1))), (0, 3, 1, 2))
        return F.sigmoid(x) * lx  # difference here


class ContextGating(nn.Module):
    """
    https://github.com/frednam93/FDY-SED/blob/main/utils/model.py#L8
    """

    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x):
        # x: [batch_size, C, T, F]
        lx = torch.permute(self.linear(torch.permute(x, (0, 2, 3, 1))), (0, 3, 1, 2))
        return F.sigmoid(lx) * x  # difference here


class SoftmaxWithTemperature(nn.Module):
    
    def __init__(self, dim, temperature: int = 30):
        super().__init__()
        self.dim = dim
        self.temperature = temperature

    def forward(self, x):
        return F.softmax(x / self.temperature, dim=self.dim)


class FDY(nn.Module):
    """
    Frequency dynamic convolution based on https://arxiv.org/pdf/2203.15296.pdf
    """

    def __init__(self, in_channels, out_channels, n_basis_kernels, kernel_size, stride=1, padding=1):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.n_basis_kernels = n_basis_kernels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        self.attn_1d_conv = nn.Sequential(
            nn.Conv1d(in_channels=in_channels, out_channels=n_basis_kernels, kernel_size=kernel_size, stride=stride, padding=padding,
                      bias=False),
            nn.BatchNorm1d(n_basis_kernels),
            nn.ReLU(),  
            nn.Conv1d(in_channels=n_basis_kernels, out_channels=n_basis_kernels, kernel_size=1, bias=True),
            SoftmaxWithTemperature(dim=1)  # probability distribution along kernels axis
        )

        self.weight = nn.Parameter(
            torch.randn(n_basis_kernels, out_channels, in_channels, kernel_size, kernel_size),
            requires_grad=True
        )
        self.bias = nn.Parameter(torch.randn(n_basis_kernels, out_channels), requires_grad=True)

    def forward(self, x):
        # x: [batch_size, C, T, n_mels]

        batch_size = x.shape[0]
        
        attn_w = x.mean(dim=2)  # 2 is the time axis, [batch_size, C, F]
        attn_w = self.attn_1d_conv(attn_w)  # [batch_size, K, F]
        attn_w = attn_w.unsqueeze(dim=2).unsqueeze(dim=2)  # [batch_size, K, 1, 1, F]
        
        W = self.weight.view(-1, self.in_channels, self.kernel_size, self.kernel_size)
        B = self.bias.view(-1)
        
        y = F.conv2d(input=x, weight=W, bias=B, stride=self.stride, padding=self.padding)
        y = y.view(batch_size, self.n_basis_kernels, self.out_channels, y.shape[-2], y.shape[-1])
        # y: [batch_size, K, C, T, F]

        out = (y * attn_w).sum(dim=1)  # [batch_size, C, T, F]

        return out


class LKAConv(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, 5, padding=2, groups=dim),
            nn.Conv2d(dim, dim, 7, stride=1, padding=9, groups=dim, dilation=3),
            nn.Conv2d(dim, dim, 1)
        )

    def forward(self, x):
        return x * self.conv(x)


class Attention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv2d(d_model, d_model, 1),
            nn.GELU(),
            LKAConv(d_model),
            nn.Conv2d(d_model, d_model, 1)
        )

    def forward(self, x):
        return x + self.attn(x)


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.dwconv = nn.Conv2d(
            in_channels=hidden_features,
            out_channels=hidden_features,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
            groups=hidden_features
        )
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = F.dropout(x, p=0.1)
        x = self.fc2(x)
        x = F.dropout(x, p=0.1)
        return x


class LKA(nn.Module):
    """
    Large Kernel Attention based on https://arxiv.org/pdf/2202.09741v3.pdf
    """
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.bn1 = nn.BatchNorm2d(channels)
        self.attn = Attention(channels)
        self.bn2 = nn.BatchNorm2d(channels)
        self.mlp = MLP(in_features=channels, hidden_features=channels, out_features=channels)

        self.attn_scale = nn.Parameter(torch.full(size=(1, channels, 1, 1), fill_value=0.01), requires_grad=True)
        self.mlp_scale = nn.Parameter(torch.full(size=(1, channels, 1, 1), fill_value=0.01), requires_grad=True)

    def forward(self, x):
        # x: [batch_size, C, T, F]
        x = x + self.attn(self.bn1(x)) * self.attn_scale
        x = x + self.mlp(self.bn2(x)) * self.mlp_scale
        return x


class FDY_LKA_Block(nn.Module):
    
    def __init__(self, in_channels, out_channels, n_basis_kernels, kernel_size, avg_kernel_size):
        super().__init__()
        self.block = nn.Sequential(
            FDY(in_channels=in_channels, out_channels=out_channels, n_basis_kernels=n_basis_kernels, kernel_size=kernel_size),
            nn.BatchNorm2d(out_channels),
            ContextGating(out_channels),
            LKA(channels=out_channels),
            nn.AvgPool2d(avg_kernel_size)
        )

    def forward(self, x):
        x = self.block(x)
        return x
    
    def describe_size(self, name: str = "", tab: str = "", total_params: int = None):
        n_params = calculate_number_of_parameters(self)
        if total_params is None:
            total_params = n_params
        print(f"{tab}{name} params : {n_params} | {round(100 * n_params / total_params, 2)}%")


class FDY_LKA_CRNN_SED_Model(nn.Module):

    def __init__(
        self,
        use_embeddings: bool = False,
        use_log_mel_spec_derivative_over_time: bool = False,
        channels: List[int] = None,
        n_basis_kernels: List[int] = None,
        kernel_size: List[int] = None,
        avg_kernel_size: List[List[int]] = None
    ):
        super().__init__()
        
        self.use_embeddings = use_embeddings
        self.use_log_mel_spec_derivative_over_time = use_log_mel_spec_derivative_over_time

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=channels[0], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(channels[0]),
            GatedLinearUnit(channels[0]),
            nn.AvgPool2d(kernel_size=2)
        )

        self.fdy_lka_blocks = []
        for i in range(len(kernel_size)):
            self.fdy_lka_blocks.append(FDY_LKA_Block(
                in_channels=channels[i],
                out_channels=channels[i + 1],
                n_basis_kernels=n_basis_kernels[i],
                kernel_size=kernel_size[i],
                avg_kernel_size=tuple(avg_kernel_size[i])
            ))
        self.fdy_lka_blocks = nn.Sequential(*self.fdy_lka_blocks)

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
        x = self.stem(x)  # [batch_size, C, T, F]

        x = self.fdy_lka_blocks(x)
        # for block in self.fdy_lka_blocks:
        #     x = block(x)   
        # x: [batch_size, C, T, 1 or 2]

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
    
    def describe_size(self, name: str = "fdy_lka_crnn", tab: str = "", total_params: int = None):
        n_params = calculate_number_of_parameters(self)
        if total_params is None:
            total_params = n_params
        print(f"{tab}{name} params : {n_params} | {round(100 * n_params / total_params, 2)}%")
        print(f"{tab}  {name}.stem params : {calculate_number_of_parameters(self.stem)} | "
              f"{round(100 * calculate_number_of_parameters(self.stem) / total_params, 2)}%")
        for i, b in enumerate(self.fdy_lka_blocks):
            b.describe_size(name + ".block[{i}]", tab + "  ", total_params)
        print(f"{tab}  {name}.rnn params : {calculate_number_of_parameters(self.rnn)} | "
              f"{round(100 * calculate_number_of_parameters(self.rnn) / total_params, 2)}%")
        print(f"{tab}  {name}.fc params : {calculate_number_of_parameters(self.fc)} | "
              f"{round(100 * calculate_number_of_parameters(self.fc) / total_params, 2)}%")
        print(f"{tab}  {name}.attn_fc params : {calculate_number_of_parameters(self.attn_fc)} | "
              f"{round(100 * calculate_number_of_parameters(self.attn_fc) / total_params, 2)}%")


if __name__ == "__main__":
    net = FDY_LKA_CRNN_SED_Model(use_log_mel_spec_derivative_over_time=False)
    log_mel_specs = torch.randn((48, 128, 1001))
    lens = torch.full((48,), 1001)
    strong, weak = net(log_mel_specs, lens)
    print(strong.shape, weak.shape)
