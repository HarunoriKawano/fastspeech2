import torch

from model import FastSpeech2, Config


if __name__ == '__main__':
    inputs = torch.randint(50, (4, 100))
    durations = torch.ones_like(inputs) + 1

    config = Config(256, 50, 4, 9, 1024, 2, 200, 4, 9, 1024, 2, 400, 80, 3, 256)
    model = FastSpeech2(config)

    out = model(inputs, durations)
    print(out.shape)