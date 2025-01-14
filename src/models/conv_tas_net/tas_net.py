import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np
import argparse
from omegaconf import OmegaConf
import os
from src.utils import load_class_by_config


class cLN(nn.Module):
    def __init__(self, dimension, eps = 1e-8, trainable=True):
        super(cLN, self).__init__()
        
        self.eps = eps
        if trainable:
            self.gain = nn.Parameter(torch.ones(1, dimension, 1))
            self.bias = nn.Parameter(torch.zeros(1, dimension, 1))
        else:
            self.gain = Variable(torch.ones(1, dimension, 1), requires_grad=False)
            self.bias = Variable(torch.zeros(1, dimension, 1), requires_grad=False)

    def forward(self, input):
        # input size: (Batch, Freq, Time)
        # cumulative mean for each time step
        
        batch_size = input.size(0)
        channel = input.size(1)
        time_step = input.size(2)
        
        step_sum = input.sum(1)  # B, T
        step_pow_sum = input.pow(2).sum(1)  # B, T
        cum_sum = torch.cumsum(step_sum, dim=1)  # B, T
        cum_pow_sum = torch.cumsum(step_pow_sum, dim=1)  # B, T
        
        entry_cnt = np.arange(channel, channel*(time_step+1), channel)
        entry_cnt = torch.from_numpy(entry_cnt).type(input.type())
        entry_cnt = entry_cnt.view(1, -1).expand_as(cum_sum)
        
        cum_mean = cum_sum / entry_cnt  # B, T
        cum_var = (cum_pow_sum - 2 * cum_mean * cum_sum) / entry_cnt + cum_mean.pow(2)  # B, T
        cum_std = (cum_var + self.eps).sqrt()  # B, T
        
        cum_mean = cum_mean.unsqueeze(1)
        cum_std = cum_std.unsqueeze(1)
        
        x = (input - cum_mean.expand_as(input)) / cum_std.expand_as(input)
        return x * self.gain.expand_as(x).type(x.type()) + self.bias.expand_as(x).type(x.type())
            
            
class DepthConv1d(nn.Module):

    def __init__(self, input_channel, hidden_channel, kernel, padding, dilation=1, skip=True, causal=False):
        super(DepthConv1d, self).__init__()
        
        self.causal = causal
        self.skip = skip
        
        self.conv1d = nn.Conv1d(input_channel, hidden_channel, 1)
        if self.causal:
            self.padding = (kernel - 1) * dilation
        else:
            self.padding = padding
        self.dconv1d = nn.Conv1d(hidden_channel, hidden_channel, kernel, dilation=dilation,
          groups=hidden_channel,
          padding=self.padding)
        self.res_out = nn.Conv1d(hidden_channel, input_channel, 1)
        self.nonlinearity1 = nn.PReLU()
        self.nonlinearity2 = nn.PReLU()
        if self.causal:
            self.reg1 = cLN(hidden_channel, eps=1e-08)
            self.reg2 = cLN(hidden_channel, eps=1e-08)
        else:
            self.reg1 = nn.GroupNorm(1, hidden_channel, eps=1e-08)
            self.reg2 = nn.GroupNorm(1, hidden_channel, eps=1e-08)
        
        if self.skip:
            self.skip_out = nn.Conv1d(hidden_channel, input_channel, 1)

    def forward(self, input):
        output = self.reg1(self.nonlinearity1(self.conv1d(input)))
        if self.causal:
            output = self.reg2(self.nonlinearity2(self.dconv1d(output)[:,:,:-self.padding]))
        else:
            output = self.reg2(self.nonlinearity2(self.dconv1d(output)))
        residual = self.res_out(output)
        if self.skip:
            skip = self.skip_out(output)
            return residual, skip
        else:
            return residual
        

# temporal convolutional network
class TCN(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        BN_dim,
        hidden_dim,
        layer,
        stack,
        kernel=3,
        skip=True,
        causal=False,
        dilated=True
    ):
        super(TCN, self).__init__()
        
        # input is a sequence of features of shape (B, N, L)

        # normalization
        if not causal:
            self.LN = nn.GroupNorm(1, input_dim, eps=1e-8)
        else:
            self.LN = cLN(input_dim, eps=1e-8)

        self.BN = nn.Conv1d(input_dim, BN_dim, 1)

        # TCN for feature extraction
        self.receptive_field = 0
        self.dilated = dilated

        self.TCN = nn.ModuleList([])
        for s in range(stack):
            for i in range(layer):
                if self.dilated:
                    self.TCN.append(DepthConv1d(BN_dim, hidden_dim, kernel, dilation=2**i, padding=2**i, skip=skip, causal=causal)) 
                else:
                    self.TCN.append(DepthConv1d(BN_dim, hidden_dim, kernel, dilation=1, padding=1, skip=skip, causal=causal))   
                if i == 0 and s == 0:
                    self.receptive_field += kernel
                else:
                    if self.dilated:
                        self.receptive_field += (kernel - 1) * 2**i
                    else:
                        self.receptive_field += (kernel - 1)
                    
        #print("Receptive field: {:3d} frames.".format(self.receptive_field))
        
        # output layer
        
        self.output = nn.Sequential(nn.PReLU(),
                                    nn.Conv1d(BN_dim, output_dim, 1)
                                   )

        self.skip = skip
        
    def forward(self, input):
        
        # input shape: (B, N, L)
        
        # normalization
        output = self.BN(self.LN(input))
        
        # pass to TCN
        if self.skip:
            skip_connection = 0.
            for i in range(len(self.TCN)):
                residual, skip = self.TCN[i](output)
                output = output + residual
                skip_connection = skip_connection + skip
                
            tcn_bottleneck_features = skip_connection
        else:
            for i in range(len(self.TCN)):
                residual = self.TCN[i](output)
                output = output + residual
            
            tcn_bottleneck_features = output

        # output layer
        if self.skip:
            output = self.output(skip_connection)
        else:
            output = self.output(output)
        
        return output, tcn_bottleneck_features


# Conv-TasNet
# https://github.com/naplab/Conv-TasNet/tree/master
class TasNet(nn.Module):
    def __init__(
        self,
        enc_dim=512,
        feature_dim=128,
        sr=16000,
        win=2,
        layer=8,    
        stack=3,
        kernel=3,
        max_num_spk=3,
        causal=False
    ):
        super(TasNet, self).__init__()
        
        # hyper parameters
        self.max_num_spk = max_num_spk

        self.enc_dim = enc_dim
        self.feature_dim = feature_dim

        self.win = int(sr*win/1000)
        self.stride = self.win // 2

        self.layer = layer
        self.stack = stack
        self.kernel = kernel

        self.causal = causal

        # input encoder
        self.encoder = nn.Conv1d(1, self.enc_dim, self.win, bias=False, stride=self.stride)

        assert max_num_spk >= 1
        # TCN separator
        self.TCNs = nn.ModuleList([  # for correct indexing 
            TCN(self.enc_dim,
                self.enc_dim * num_spk,
                self.feature_dim,
                self.feature_dim * 4,
                self.layer,
                self.stack,
                self.kernel,
                causal=self.causal
            )
            for num_spk in range(1, max_num_spk + 1)
        ])

        self.receptive_field = self.TCNs[0].receptive_field

        # output decoder
        self.decoder = nn.ConvTranspose1d(self.enc_dim, 1, self.win, bias=False, stride=self.stride)

    def pad_signal(self, input):

        # input is the waveforms: (B, T) or (B, C, T)
        # reshape and padding
        if input.dim() not in [2, 3]:
            raise RuntimeError("Input can only be 2 or 3 dimensional.")
        
        if input.dim() == 2:
            input = input.unsqueeze(1)
            
        batch_size, n_channels, nsample = input.shape

        rest = self.win - (self.stride + nsample % self.win) % self.win
        if rest > 0:
            pad = Variable(torch.zeros(batch_size, n_channels, rest)).type(input.type())
            input = torch.cat([input, pad], dim=2)
        
        pad_aux = Variable(torch.zeros(batch_size, n_channels, self.stride)).type(input.type())
        input = torch.cat([pad_aux, input, pad_aux], 2)

        return input, rest

    def forward(self, input, num_spk, *args, **kwargs):
        # input: [batch_size, C=1, T]
        batch_size, _, T = input.shape

        # padding
        output, rest = self.pad_signal(input)
        batch_size = output.size(0)

        # waveform encoder
        enc_output = self.encoder(output)  # B, N, L

        num_spk_to_output = {}

        for num_spk_i in range(1, self.max_num_spk + 1):
            num_spk_mask = num_spk == num_spk_i
            num_spk_batch_size = num_spk_mask.sum().item()

            if num_spk_batch_size == 0:
                continue

            # generate masks
            tcn_output, tcn_bottleneck_features = self.TCNs[num_spk_i - 1](enc_output[num_spk_mask])
            # tcn_bottleneck_features: [batch_size, feature_dim, L]
            masks = torch.sigmoid(tcn_output).view(num_spk_batch_size, num_spk_i, self.enc_dim, -1)  # B, C, N, L
            masked_output = enc_output[num_spk_mask].unsqueeze(1) * masks  # B, C, N, L
            
            # waveform decoder
            output = self.decoder(masked_output.view(num_spk_batch_size * num_spk_i, self.enc_dim, -1))  # B * C, 1, L
            output = output[:, :, self.stride: -(rest + self.stride)].contiguous()  # B * C, 1, L
            output = output.view(num_spk_batch_size, num_spk_i, -1)  # B, C=num_spk, T

            num_spk_to_output[num_spk_i] = {
                "output": output,
                "tcn_bottleneck_features": tcn_bottleneck_features
            }

        return {"num_spk_to_output": num_spk_to_output}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser.parse_args()


def main(args):
    cfg = OmegaConf.load(args.config)
    cfg["model"]["exp_dir"] = os.path.abspath(os.path.dirname(args.config))
    model = load_class_by_config(cfg.model)
    
    conv_tas_net = model.net.common

    x = torch.randn((16, 1, 1000))
    y, _ = conv_tas_net(x, num_spk=3)
    print(y.shape)


if __name__ == "__main__":
    args = parse_args()
    main(args)
