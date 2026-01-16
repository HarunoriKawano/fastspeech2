import math
import torch
from torch import nn


class PositionalEncoder(nn.Module):
    def __init__(self, hidden_size, max_length):
        super(PositionalEncoder, self).__init__()
        pe = torch.zeros(max_length, hidden_size)
        position = torch.arange(0, max_length, dtype=torch.float).unsqueeze(1)

        div_term = torch.exp(torch.arange(0, hidden_size, 2).float() * (-math.log(10000.0) / hidden_size))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)

        self.pe = pe

    def forward(self, hidden_states):
        hidden_states = hidden_states + self.pe[:, :hidden_states.size(1), :]
        return hidden_states
