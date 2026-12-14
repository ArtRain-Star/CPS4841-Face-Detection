"""Small CNN for the CPS 4841 face-image comparison."""
# ChatGPT/Codex assisted with the model implementation.
from torch import nn


def small_cnn():
    layers = []
    # Each block halves spatial size, taking 96x96 RGB inputs down to 12x12.
    for incoming, outgoing in [(3, 24), (24, 48), (48, 96)]:
        layers.extend([nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False),
                       nn.BatchNorm2d(outgoing), nn.ReLU(), nn.MaxPool2d(2)])
    # Pool to 96 x 2 x 2 before producing two unnormalized class logits.
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
                         nn.Dropout(0.2), nn.Linear(384, 2))


