"""Small residual decoder for details absent from a coarse ViT patch grid."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class EdgeGuidedDecoder(nn.Module):
    """RGB/gradient detail guided by semantic features; identity at initialization.

    It predicts a bounded logit residual, not a second unconstrained anomaly
    map. Image gradients are fixed filters and do not require extra annotation.
    """

    def __init__(self, semantic_dim, width=32, max_delta=2.):
        super().__init__()
        groups = math.gcd(width, 8)
        self.max_delta = float(max_delta)
        self.register_buffer("sobel", torch.tensor([[[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                                   [[-1., -2, -1], [0, 0, 0], [1, 2, 1]]])[:, None] / 8)
        self.rgb = nn.Sequential(
            nn.Conv2d(5, width, 3, stride=2, padding=1), nn.GroupNorm(groups, width), nn.GELU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1), nn.GroupNorm(groups, width), nn.GELU(),
        )
        self.semantic = nn.Sequential(nn.Conv2d(semantic_dim, width, 1), nn.GroupNorm(groups, width), nn.GELU())
        self.fuse = nn.Sequential(nn.Conv2d(width * 2 + 1, width, 3, padding=1),
                                  nn.GroupNorm(groups, width), nn.GELU(),
                                  nn.Conv2d(width, width, 3, padding=1, groups=width), nn.GELU())
        self.predict = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.predict.weight)
        nn.init.zeros_(self.predict.bias)

    def forward(self, images, embedding, coarse_logits):
        gray = images.float().mean(1, keepdim=True)
        # Replication prevents a synthetic high-contrast border around the image.
        gradients = F.conv2d(F.pad(gray, (1, 1, 1, 1), mode="replicate"), self.sobel.float())
        detail = self.rgb(torch.cat([images, gradients.to(images.dtype)], dim=1))
        size = detail.shape[-2:]
        semantic = F.interpolate(self.semantic(embedding), size, mode="bilinear", align_corners=False)
        baseline = F.interpolate(coarse_logits.float(), size, mode="bilinear", align_corners=False)
        proposed = self.predict(self.fuse(torch.cat([detail, semantic, baseline.to(detail.dtype)], 1))).float()
        delta = self.max_delta * torch.tanh(proposed / self.max_delta)
        return baseline + delta, delta


def boundary_focal_loss(logits, target, gamma=2.):
    """Balanced focal supervision on both sides of real mask boundaries only."""
    target = target.float()
    dilated = F.max_pool2d(target, 3, stride=1, padding=1)
    eroded = -F.max_pool2d(-target, 3, stride=1, padding=1)
    band = (dilated - eroded) > 0
    if not band.any():
        return logits.float().sum() * 0
    values = logits.float()
    probability = values.sigmoid()
    correct = probability * target + (1 - probability) * (1 - target)
    focal = F.binary_cross_entropy_with_logits(values, target, reduction="none") * (1 - correct).pow(gamma)
    terms = []
    for weight in (target, 1 - target):
        weight = weight * band
        if weight.sum() > 0:
            terms.append((focal * weight).sum() / weight.sum())
    return torch.stack(terms).mean() if terms else values.sum() * 0
