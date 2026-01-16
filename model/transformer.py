from torch import nn

class FeedForwardTransformer(nn.Module):
    def __init__(self, hidden_size, num_attention_heads, intermediate_size, ffn_kernel_size, num_layers):
        super().__init__()
        self.transformer_blocks = nn.ModuleList([TransformerBlock(hidden_size, num_attention_heads, intermediate_size, ffn_kernel_size) for _ in range(num_layers)])

    def forward(self, hidden_states):
        for block in self.transformer_blocks:
            hidden_states = block(hidden_states)
        return hidden_states


class TransformerBlock(nn.Module):
    def __init__(self, hidden_size, num_attention_heads, intermediate_size, ffn_kernel_size):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=num_attention_heads)
        self.layer_norm1 = nn.LayerNorm(hidden_size)
        self.conv_ffn = ConvFFN(hidden_size, intermediate_size, ffn_kernel_size)
        self.layer_norm2 = nn.LayerNorm(hidden_size)

    def forward(self, hidden_states):
        residual = hidden_states.clone()
        hidden_states, _ = self.attention(hidden_states, hidden_states, hidden_states, need_weights=False)
        hidden_states = self.layer_norm1(hidden_states + residual)

        residual = hidden_states.clone()
        hidden_states = self.conv_ffn(hidden_states)
        hidden_states = self.layer_norm2(hidden_states + residual)

        return hidden_states


class ConvFFN(nn.Module):
    def __init__(self, hidden_size, intermediate_size, kernel_size):
        super().__init__()
        assert kernel_size % 2 == 1
        self.conv1 = nn.Conv1d(hidden_size, intermediate_size, kernel_size, padding=(kernel_size-1)//2)
        self.conv2 = nn.Conv1d(intermediate_size, hidden_size, kernel_size=1)
        self.relu = nn.ReLU()

    def forward(self, hidden_states):
        hidden_states = hidden_states.transpose(1, 2)

        hidden_states = self.conv1(hidden_states)
        hidden_states = self.relu(hidden_states)
        hidden_states = self.conv2(hidden_states)

        hidden_states = hidden_states.transpose(1, 2)
        return hidden_states