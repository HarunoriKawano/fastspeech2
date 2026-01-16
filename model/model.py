from torch import nn

from model.transformer import FeedForwardTransformer
from model.embedding import PhonemeEmbedding
from model.variance_adaptor import VarianceAdaptor
from model.decoder import MelSpectrogramDecoder
from model.config import Config

class FastSpeech2(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.phoneme_embedding = PhonemeEmbedding(config.hidden_size, config.vocabulary_size, config.encoder_max_length)
        self.encoder = FeedForwardTransformer(config.hidden_size, config.num_encoder_attention_heads,
                                              config.encoder_intermediate_size, config.encoder_kernel_size,
                                              config.num_encoder_layers)
        self.variance_adaptor = VarianceAdaptor(config.hidden_size, config.variance_predictor_conv_size,
                                                config.variance_predictor_kernel_size, config.decoder_max_length)
        self.mel_spec_decoder = MelSpectrogramDecoder(config.hidden_size, config.num_decoder_attention_heads,
                                                      config.decoder_intermediate_size, config.decoder_kernel_size,
                                                      config.num_decoder_layers, config.num_mels)

    def forward(self, inputs, duration_labels=None):
        hidden_states = self.phoneme_embedding(inputs)
        hidden_states = self.encoder(hidden_states)
        hidden_states, _, _, _ = self.variance_adaptor(hidden_states, duration_labels)
        out = self.mel_spec_decoder(hidden_states)

        return out
