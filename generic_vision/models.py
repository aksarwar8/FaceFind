"""Small generic networks with a shared, transferable spatial encoder."""
import torch
from torch import nn
from torch.nn import functional as F

from generic_vision.data import CLASSES


def block(inputs, channels):
    layers = []
    for width in (inputs, channels):
        layers.extend((nn.Conv2d(width, channels, 3, padding=1, bias=False),
                       nn.BatchNorm2d(channels), nn.ReLU()))
    return nn.Sequential(*layers)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = block(3, 8)
        self.second = block(8, 16)
        self.third = block(16, 32)

    def forward(self, x):
        first = self.first(x)
        second = self.second(F.max_pool2d(first, 2))
        third = self.third(F.max_pool2d(second, 2))
        return first, second, third


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(128, len(CLASSES)))

    def forward(self, x):
        return self.head(self.encoder(x)[-1])


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.second = block(48, 16)
        self.first = block(24, 8)
        self.head = nn.Conv2d(8, 1, 1)

    def forward(self, x):
        first, second, third = self.encoder(x)
        up = F.interpolate(third, size=second.shape[-2:], mode="nearest")
        up = self.second(torch.cat((up, second), dim=1))
        up = F.interpolate(up, size=first.shape[-2:], mode="nearest")
        return self.head(self.first(torch.cat((up, first), dim=1))).squeeze(1)


def build(task):
    if task == "classification":
        return Classifier()
    if task == "segmentation":
        return UNet()
    raise ValueError("Unknown vision task")


def segmentation_loss(logits, targets, name):
    if logits.shape != targets.shape or logits.ndim != 3 or name not in ("bce", "bce_dice"):
        raise ValueError("Expected aligned batch-height-width logits and masks")
    valid = targets >= 0
    target = targets.clamp_min(0).to(dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    result = (bce*valid).sum()/valid.sum().clamp_min(1)
    if name == "bce":
        return result
    probability = logits.sigmoid()*valid
    axes = (1, 2)
    dice = (2*(probability*target).sum(dim=axes)+1)/(probability.sum(dim=axes)+target.sum(dim=axes)+1)
    return result+(1-dice).mean()
