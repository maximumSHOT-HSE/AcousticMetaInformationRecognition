import torch.nn as nn
import torch
from src.utils import calculate_number_of_parameters


class RNNDecoder(nn.Module):
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.rnn = nn.GRU(**config.rnn)
        self.fc = nn.Sequential(
            nn.Linear(config.rnn.num_layers * config.rnn.hidden_size, config.n_labels),
            nn.Sigmoid()
        )
        self.attn_fc = nn.Sequential(
            nn.Linear(config.rnn.num_layers * config.rnn.hidden_size, config.n_labels),
            nn.Softmax(dim=1)
        )
    
    def forward(self, x):
        # x: [batch_size, T, F]
        # print("==RNN==")
        # print(x.shape)
        x = self.rnn(x)[0]
        # print(x.shape)
        
        strong_pred = self.fc(x)  # [batch_size, T, n_labels]
        strong_pred = torch.permute(strong_pred, (0, 2, 1))  # [batch_size, n_labels, T]
        
        # self attention for weak predictions
        attn = self.attn_fc(x)  # [batch_size, T, n_labels]
        attn = torch.permute(attn, (0, 2, 1))  # [batch_size, n_labels, T]
        weak_pred = (strong_pred * attn).sum(dim=2)  # [batch_size, n_labels]

        strong_pred = torch.clamp(strong_pred, min=0, max=1)
        weak_pred = torch.clamp(weak_pred, min=0, max=1)
        
        # print(strong_pred.shape, weak_pred.shape)
        
        # print("==RNN==")
        return strong_pred, weak_pred
