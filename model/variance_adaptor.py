import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from model.positiona_encoder import PositionalEncoder

class VarianceAdaptor(nn.Module):
    def __init__(self, hidden_size, conv_hidden_size, kernel_size, max_length):
        super().__init__()
        self.duration_predictor = DurationPredictor(hidden_size, conv_hidden_size, kernel_size)
        self.pitch_predictor = PredictorWithEmbedding(hidden_size, conv_hidden_size, kernel_size)
        self.energy_predictor = PredictorWithEmbedding(hidden_size, conv_hidden_size, kernel_size)
        self.positional_encoder = PositionalEncoder(hidden_size, max_length)

    def forward(self, hidden_states, duration_labels=None):
        hidden_states, predicted_durations = self.duration_predictor(hidden_states, duration_labels)
        pitch_embedding, predicted_pitches = self.pitch_predictor(hidden_states)
        energy_embedding, predicted_energies = self.energy_predictor(hidden_states)

        hidden_states = hidden_states + pitch_embedding + energy_embedding

        return hidden_states, predicted_durations, predicted_pitches, predicted_energies



class PredictorWithEmbedding(nn.Module):
    def __init__(self, hidden_size, conv_hidden_size, kernel_size):
        super().__init__()
        self.predictor = Predictor(hidden_size, conv_hidden_size, kernel_size)
        self.embedding = nn.Linear(1, hidden_size)

    def forward(self, hidden_states):
        predicted_values = self.predictor(hidden_states)
        embedding = self.embedding(predicted_values)

        return embedding, predicted_values



class DurationPredictor(nn.Module):
    def __init__(self, hidden_size, conv_hidden_size, kernel_size):
        super().__init__()
        self.predictor = Predictor(hidden_size, conv_hidden_size, kernel_size)

    def forward(self, hidden_states, duration_labels=None):
        predicted_durations = self.predictor(hidden_states)

        # 学習時は予測値が後に影響するため、正解の長さを用いる
        if duration_labels is None:
            durations = torch.exp(predicted_durations) - 1

            durations = torch.clamp(durations, min=0)
            durations = torch.round(durations).long()

            durations[durations <= 0] = 1
            hidden_states = self.expand_sequence(hidden_states, durations)

        else:
            print(hidden_states.shape)
            hidden_states = self.expand_sequence(hidden_states, duration_labels)

        return hidden_states, predicted_durations

    @staticmethod
    def expand_sequence(hidden_states, durations):
        expanded_outputs = []
        for i in range(hidden_states.size(0)):
            single_output = hidden_states[i]
            single_duration = durations[i]

            expanded = torch.repeat_interleave(single_output, single_duration, dim=0)
            expanded_outputs.append(expanded)

        return pad_sequence(expanded_outputs, batch_first=True)


class Predictor(nn.Module):
    def __init__(self, hidden_size, conv_hidden_size, kernel_size):
        super().__init__()
        self.conv1 = ConvLayer(hidden_size, conv_hidden_size, kernel_size)
        self.conv2 = ConvLayer(conv_hidden_size, hidden_size, kernel_size)
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, hidden_states):
        hidden_states = self.conv1(hidden_states)
        hidden_states = self.conv2(hidden_states)
        predicted_values = self.linear(hidden_states)

        return predicted_values


class ConvLayer(nn.Module):
    def __init__(self, in_hidden_size, out_hidden_size, kernel_size):
        super().__init__()
        assert kernel_size % 2 == 1
        self.conv = nn.Conv1d(in_hidden_size, out_hidden_size, kernel_size=kernel_size, padding=(kernel_size-1)//2)
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(out_hidden_size)
        self.dropout = nn.Dropout(0.1)

    def forward(self, hidden_states):
        hidden_states = hidden_states.transpose(1, 2)
        hidden_states = self.conv(hidden_states)
        hidden_states = self.relu(hidden_states)
        hidden_states = hidden_states.transpose(1, 2)
        hidden_states = self.layer_norm(hidden_states)
        hidden_states = self.dropout(hidden_states)

        return hidden_states

