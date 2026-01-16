from torch import nn

from model.transformer import FeedForwardTransformer


class MelSpectrogramDecoder(nn.Module):
    def __init__(self, hidden_size, num_attention_heads, intermediate_size, ffn_kernel_size, num_layers, num_mels):
        super().__init__()
        self.fft = FeedForwardTransformer(hidden_size, num_attention_heads, intermediate_size, ffn_kernel_size, num_layers)
        self.out_linear = nn.Linear(hidden_size, num_mels)

    def forward(self, hidden_states):
        hidden_states = self.fft(hidden_states)
        out = self.out_linear(hidden_states)

        return out.transpose(1, 2)
