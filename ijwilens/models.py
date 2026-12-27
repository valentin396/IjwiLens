"""Two small encoders that map a sound or an image to the same 128-number space."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                         nn.ReLU(inplace=True), nn.MaxPool2d(2))


class ImageEncoder(nn.Module):
    dim = 256

    def __init__(self, n_classes):
        super().__init__()
        self.body = nn.Sequential(block(3, 48), block(48, 96), block(96, 192), block(192, 256))
        self.head = nn.Linear(self.dim, n_classes)

    def features(self, x):
        return self.body(x).mean((2, 3))


class AudioEncoder(nn.Module):
    dim = 512

    def __init__(self, n_classes):
        super().__init__()
        self.body = nn.Sequential(block(1, 24), block(24, 48), block(48, 96),
                                  block(96, 192), block(192, 256))
        self.drop = nn.Dropout(0.4)
        self.head = nn.Linear(self.dim, n_classes)

    def features(self, x):
        h = self.body(x).mean(2)  # average over frequency
        return torch.cat([h.mean(2), h.amax(2)], 1)  # average and max over time


class SharedSpace(nn.Module):
    """One projection per sense. Outputs have length 1, so a dot product is a similarity."""

    def __init__(self, audio_dim, image_dim, dim=128):
        super().__init__()
        self.audio = nn.Sequential(nn.Linear(audio_dim, 256), nn.ReLU(), nn.Dropout(0.3),
                                   nn.Linear(256, dim))
        self.image = nn.Sequential(nn.Linear(image_dim, 256), nn.ReLU(), nn.Dropout(0.3),
                                   nn.Linear(256, dim))

    def embed_audio(self, h):
        return F.normalize(self.audio(h), dim=1)

    def embed_image(self, h):
        return F.normalize(self.image(h), dim=1)


def cross_modal_loss(za, zi, ya, yi, temperature=0.1):
    """Supervised contrastive loss between sounds and images, in both directions.

    Every sound and image with the same class is a positive pair.
    """
    logits = za @ zi.T / temperature
    same = (ya[:, None] == yi[None]).float()
    if (same.sum(0) == 0).any() or (same.sum(1) == 0).any():
        raise ValueError("every item needs at least one partner of the same class")
    a2i = -(F.log_softmax(logits, 1) * same).sum(1) / same.sum(1)
    i2a = -(F.log_softmax(logits, 0) * same).sum(0) / same.sum(0)
    return (a2i.mean() + i2a.mean()) / 2
