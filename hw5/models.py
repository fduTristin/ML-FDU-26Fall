"""MNIST classifiers: one-hidden-layer MLP, compact CNN and pure patch ViT."""

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(784, 256), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


class AttentionBlock(nn.Module):
    def __init__(self, dim=64, heads=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=0.1, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 128), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(128, dim), nn.Dropout(0.1),
        )
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        z = self.norm1(x)
        x = x + self.dropout(self.attention(z, z, z, need_weights=False)[0])
        return x + self.mlp(self.norm2(x))


class ViT(nn.Module):
    """28x28 -> 49 nonoverlapping 4x4 patches -> 50 tokens incl. CLS."""

    def __init__(self):
        super().__init__()
        self.patch_embedding = nn.Linear(16, 64)
        self.cls = nn.Parameter(torch.zeros(1, 1, 64))
        self.position = nn.Parameter(torch.zeros(1, 50, 64))
        self.dropout = nn.Dropout(0.1)
        self.blocks = nn.Sequential(*(AttentionBlock() for _ in range(4)))
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 10))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.position, std=0.02)

    def forward(self, x):
        # unfold preserves the 2D patch grid; flatten only within each patch.
        patches = x.unfold(2, 4, 4).unfold(3, 4, 4)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(len(x), 49, 16)
        tokens = self.patch_embedding(patches)
        tokens = torch.cat((self.cls.expand(len(x), -1, -1), tokens), dim=1)
        tokens = self.dropout(tokens + self.position)
        return self.head(self.blocks(tokens)[:, 0])


def make_model(name):
    return {"mlp": MLP, "cnn": CNN, "vit": ViT}[name]()
