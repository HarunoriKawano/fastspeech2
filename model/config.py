from dataclasses import dataclass

@dataclass()
class Config:
    hidden_size: int
    vocabulary_size: int

    num_encoder_layers: int
    encoder_kernel_size: int
    encoder_intermediate_size: int
    num_encoder_attention_heads: int
    encoder_max_length: int

    num_decoder_layers: int
    decoder_kernel_size: int
    decoder_intermediate_size: int
    num_decoder_attention_heads: int
    decoder_max_length: int
    num_mels: int

    variance_predictor_kernel_size: int
    variance_predictor_conv_size: int

