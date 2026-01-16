from torch import nn

from model.positiona_encoder import PositionalEncoder

class PhonemeEmbedding(nn.Module):
    def __init__(self, hidden_size, vocabulary_size, max_length):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, hidden_size)
        self.positional_encoder = PositionalEncoder(hidden_size, max_length)

    def forward(self, inputs):
        hidden_states = self.embedding(inputs)
        hidden_states = self.positional_encoder(hidden_states)

        return hidden_states
