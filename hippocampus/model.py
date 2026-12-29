"""A small 3D U-Net and its loss."""

import torch
import torch.nn.functional as F
from torch import nn


def _block(n_in, n_out):
    layers = []
    for a, b in ((n_in, n_out), (n_out, n_out)):
        layers += [nn.Conv3d(a, b, 3, padding=1, bias=False), nn.InstanceNorm3d(b, affine=True), nn.LeakyReLU(0.01)]
    return nn.Sequential(*layers)


class UNet3D(nn.Module):
    """Three steps down, three steps up, with shortcuts that keep fine detail."""

    def __init__(self, n_classes=3, width=16):
        super().__init__()
        sizes = [width, 2 * width, 4 * width, 8 * width]
        self.down = nn.ModuleList(_block(a, b) for a, b in zip([1, *sizes[:-1]], sizes))
        self.up = nn.ModuleList(nn.ConvTranspose3d(b, a, 2, 2) for a, b in zip(sizes[:-1], sizes[1:]))
        self.merge = nn.ModuleList(_block(2 * a, a) for a in sizes[:-1])
        self.out = nn.Conv3d(width, n_classes, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else F.max_pool3d(x, 2))
            skips.append(x)
        for i in reversed(range(len(self.up))):
            x = self.merge[i](torch.cat([self.up[i](x), skips[i]], dim=1))
        return self.out(x)


def dice_ce_loss(logits, target):
    """Cross-entropy (every voxel) plus soft Dice (overlap of each part)."""
    ce = F.cross_entropy(logits, target)
    p = logits.softmax(1)
    t = F.one_hot(target, logits.shape[1]).movedim(-1, 1).float()
    dims = (0, 2, 3, 4)
    dice = (2 * (p * t).sum(dims) + 1) / (p.sum(dims) + t.sum(dims) + 1)
    return ce + 1 - dice[1:].mean()
