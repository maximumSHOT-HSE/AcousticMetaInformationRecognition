import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedLinearUnit(nn.Module):
    """
    TODO: add linear trainable layer https://github.com/frednam93/FDY-SED/blob/main/utils/model.py#L8
    """

    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x * F.sigmoid(x)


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
            nn.Softmax(dim=1)  # probability distribution along kernels axis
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
    

class LKA(nn.Module):
    """
    Large Kernel Attention based on https://arxiv.org/pdf/2202.09741v3.pdf
    """
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=5, padding=2, groups=channels),
            nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=7, stride=1, padding=9, groups=channels, dilation=3),
            nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1)
        )
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1),
            nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1, groups=channels),
            nn.GELU(),
            nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1)
        )

    def forward(self, x):
        y = self.bn1(x)
        y = self.conv1(y) * y
        x = x + y
        x = self.conv2(self.bn2(x))
        return x


class FDY_LKA_Block(nn.Module):
    
    def __init__(self, in_channels, out_channels, n_basis_kernels, kernel_size, avg_kernel_size):
        super().__init__()
        self.block = nn.Sequential(
            FDY(in_channels=in_channels, out_channels=out_channels, n_basis_kernels=n_basis_kernels, kernel_size=kernel_size),
            GatedLinearUnit(),
            nn.BatchNorm2d(out_channels),
            LKA(channels=out_channels),
            nn.AvgPool2d(avg_kernel_size)
        )

    def forward(self, x):
        x = self.block(x)
        return x


class FDY_LKA_CRNN_SED_Model(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            GatedLinearUnit(),
            nn.AvgPool2d(kernel_size=2)
        )

        self.fdy_lka_blocks = nn.Sequential(
            FDY_LKA_Block(in_channels=32, out_channels=64, n_basis_kernels=4, kernel_size=3, avg_kernel_size=(2, 2)),
            FDY_LKA_Block(in_channels=64, out_channels=128, n_basis_kernels=4, kernel_size=3, avg_kernel_size=(1, 2)),
            FDY_LKA_Block(in_channels=128, out_channels=256, n_basis_kernels=4, kernel_size=3, avg_kernel_size=(1, 2)),
            FDY_LKA_Block(in_channels=256, out_channels=256, n_basis_kernels=4, kernel_size=3, avg_kernel_size=(1, 2)),
            FDY_LKA_Block(in_channels=256, out_channels=256, n_basis_kernels=4, kernel_size=3, avg_kernel_size=(1, 2)),
            FDY_LKA_Block(in_channels=256, out_channels=256, n_basis_kernels=4, kernel_size=3, avg_kernel_size=(1, 2))
        )
        
        self.rnn = nn.GRU(input_size=256, hidden_size=256, num_layers=2, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(nn.Linear(512, 11), nn.Sigmoid())

    def forward(self, mel_spec: torch.tensor, lens: torch.tensor) -> torch.tensor:
        """
        mel_spec: tensor of shape [batch_size, n_mels, T]
        lens: tensor of shape [batch_size] contains number of frames for each of the 
              given mel-spectrogram 
        """
        x = mel_spec.unsqueeze(dim=1)  # [batch_size, 1, n_mels, T]
        x = torch.transpose(x, 2, 3)  # [batch_size, 1, T, n_mels]
        x = self.stem(x)

        x = self.fdy_lka_blocks(x)  # [batch_size, C, T, 1]
        x = x.squeeze(dim=-1)  # [batch_size, C, T]
        x = torch.transpose(x, 1, 2)  # [batch_size, T, emb_dim]

        x = self.rnn(x)[0]
        x = self.fc(x)

        return x


if __name__ == "__main__":
    mel_spec1 = torch.load("/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/dcase_2024/task_4/desed_v2/out/mel_specs/train/weak/Y0RxvhDsjL0M_30.000_40.000.npy")
    mel_spec2 = torch.load("/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/dcase_2024/task_4/desed_v2/out/mel_specs/train/weak/YAXXbSozzodM_150.000_160.000.npy")
    
    batch = torch.stack([mel_spec1, mel_spec2], dim=0)
    lens = torch.ones((2,), dtype=torch.long) * 1001
    
    fdy_lka_crnn_sed_model = FDY_LKA_CRNN_SED_Model()

    print(batch.shape, lens.shape)
    x = fdy_lka_crnn_sed_model(batch, lens)
    print(x.shape)
    print(sum(p.numel() for p in fdy_lka_crnn_sed_model.parameters() if p.requires_grad) / 1e6)
