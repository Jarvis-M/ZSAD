"""Small classification evidence heads operating on already extracted features.

These modules have no dataset identities, masks, segmentation outputs, target
statistics, or encoder calls. Pooling fractions are fixed experiment settings.
"""
from __future__ import annotations

import math
from numbers import Integral, Real

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


class MultiPrototypeHead(nn.Module):
    """Normal/anomalous cosine evidence with several modes for each class."""

    def __init__(self, channels: int, temperature: float = .1, prototypes_per_class: int = 4):
        super().__init__()
        channels = _positive_int(channels, "channels")
        self.prototypes_per_class = _positive_int(prototypes_per_class, "prototypes_per_class")
        if isinstance(temperature, bool) or not isinstance(temperature, Real) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        self.temperature = float(temperature)
        self.prototypes = nn.Parameter(torch.randn(2, self.prototypes_per_class, channels) / math.sqrt(channels))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, features: Tensor) -> Tensor:
        if (not isinstance(features, Tensor) or features.ndim != 4 or min(features.shape) < 1
                or features.shape[1] != self.prototypes.shape[-1] or not features.is_floating_point()):
            raise ValueError("features must have nonempty floating-point [B,channels,H,W] shape")
        # Similarity reductions and ranking remain float32 under mixed precision.
        with torch.autocast(device_type=features.device.type, enabled=False):
            embedding = F.normalize(features.float(), dim=1, eps=1e-6)
            prototypes = F.normalize(self.prototypes.float(), dim=-1, eps=1e-6)
            if self.prototypes_per_class == 1:
                # Exact computational compatibility with CosineAnomalyHead.
                weight = (prototypes[1, 0] - prototypes[0, 0]).reshape(1, -1, 1, 1)
                return F.conv2d(embedding, weight) / self.temperature + self.bias.float().view(1, 1, 1, 1)
            similarity = torch.einsum("bdhw,ckd->bckhw", embedding, prototypes) / self.temperature
            evidence = similarity.logsumexp(dim=2) - math.log(self.prototypes_per_class)
            return evidence[:, 1:2] - evidence[:, 0:1] + self.bias.float().view(1, 1, 1, 1)

    def diversity_loss(self) -> Tensor:
        """Mean squared off-diagonal cosine correlation within each class.

        Classes are deliberately independent: no penalty pushes normal and
        anomalous prototypes together or apart. K=1 has no pairs and is zero.
        """
        prototypes = F.normalize(self.prototypes.float(), dim=-1, eps=1e-6)
        if self.prototypes_per_class == 1:
            return prototypes.sum() * 0
        correlation = prototypes @ prototypes.transpose(-1, -2)
        pairs = ~torch.eye(self.prototypes_per_class, dtype=torch.bool, device=prototypes.device)
        return correlation[:, pairs].square().mean()


class MultiRangeEvidence(nn.Module):
    """Combine a global classifier and several fixed spatial evidence ranges.

    Gate inputs contain only the CLS logit, patch mean/population std, and the
    top-k mean at each configured fraction. The learned gate starts at equal
    global/local weight, with uniform relative weights across local ranges.
    """

    def __init__(self, fractions=(.01, .05, .2, 1.), hidden_dim: int = 16):
        super().__init__()
        values = tuple(fractions)
        if (not values or any(isinstance(value, bool) or not isinstance(value, Real)
                              or not math.isfinite(value) or not 0 < value <= 1 for value in values)
                or tuple(sorted(set(values))) != values):
            raise ValueError("fractions must be unique increasing finite values in (0,1]")
        self.fractions = tuple(float(value) for value in values)
        hidden_dim = _positive_int(hidden_dim, "hidden_dim")
        self.stats_norm = nn.LayerNorm(3 + len(self.fractions))
        self.gate = nn.Sequential(nn.Linear(3 + len(self.fractions), hidden_dim), nn.GELU(),
                                  nn.Linear(hidden_dim, 1 + len(self.fractions)))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def _validate(self, cls_logits, patch_logits, patch_tokens, cls_tokens):
        if (not isinstance(patch_logits, Tensor) or patch_logits.ndim != 4 or patch_logits.shape[1] != 1
                or min(patch_logits.shape) < 1 or not patch_logits.is_floating_point()):
            raise ValueError("patch_logits must have nonempty floating-point [B,1,H,W] shape")
        batch, _, height, width = patch_logits.shape
        if (not isinstance(cls_logits, Tensor) or cls_logits.shape != (batch,)
                or not cls_logits.is_floating_point()):
            raise ValueError("cls_logits must have floating-point [B] shape")
        if (not isinstance(patch_tokens, Tensor) or patch_tokens.ndim != 3
                or patch_tokens.shape[:2] != (batch, height * width) or patch_tokens.shape[2] < 1
                or not patch_tokens.is_floating_point()):
            raise ValueError("patch_tokens must have floating-point [B,H*W,D] shape")
        if (not isinstance(cls_tokens, Tensor) or cls_tokens.shape != (batch, patch_tokens.shape[2])
                or not cls_tokens.is_floating_point()):
            raise ValueError("cls_tokens must have floating-point [B,D] shape")
        if any(value.device != patch_logits.device for value in (cls_logits, patch_tokens, cls_tokens)):
            raise ValueError("All evidence inputs must be on the same device")

    def forward(self, cls_logits: Tensor, patch_logits: Tensor, patch_tokens: Tensor, cls_tokens: Tensor) -> dict[str, Tensor]:
        self._validate(cls_logits, patch_logits, patch_tokens, cls_tokens)
        with torch.autocast(device_type=patch_logits.device.type, enabled=False):
            logits = patch_logits.float().flatten(1)
            global_logit = cls_logits.float()
            unit_tokens = F.normalize(patch_tokens.float(), dim=-1, eps=1e-6)
            range_logits, range_features = [], []
            count = logits.shape[1]
            for fraction in self.fractions:
                k = max(1, math.ceil(count * fraction))
                selected = logits.topk(k, dim=1).values
                range_logits.append(selected.mean(dim=1))
                # Tie-aware feature selection avoids arbitrary token-index
                # dependence when multiple patches share the kth score. Tied
                # boundary tokens divide the remaining top-k mass equally.
                boundary = selected[:, -1:]
                above, tied = logits > boundary, logits == boundary
                remaining = k - above.sum(dim=1, keepdim=True)
                selection = above.float() + tied.float() * (remaining / tied.sum(dim=1, keepdim=True).clamp_min(1))
                range_features.append(torch.einsum("bn,bnd->bd", selection, unit_tokens) / k)
            local_logits = torch.stack(range_logits, dim=1)
            stats = torch.cat([global_logit[:, None], logits.mean(1, keepdim=True),
                               logits.std(1, unbiased=False, keepdim=True), local_logits], dim=1)
            gates = self.gate(self.stats_norm(stats))
            global_weight = .1 + .8 * gates[:, :1].sigmoid()
            local_weights = gates[:, 1:].softmax(dim=1)
            mil_logit = (local_weights * local_logits).sum(dim=1)
            logit = global_weight[:, 0] * global_logit + (1 - global_weight[:, 0]) * mil_logit
            weights = torch.cat([global_weight, (1 - global_weight) * local_weights], dim=1)
            local_feature = (local_weights[:, :, None] * torch.stack(range_features, dim=1)).sum(dim=1)
            local_unit = F.normalize(local_feature, dim=-1, eps=1e-6)
            global_unit = F.normalize(cls_tokens.float(), dim=-1, eps=1e-6)
            descriptor = torch.cat([global_weight.sqrt() * global_unit,
                                    (1 - global_weight).sqrt() * local_unit], dim=1)
            descriptor = F.normalize(descriptor, dim=-1, eps=1e-6)
            return {"logit": logit, "mil_logit": mil_logit, "descriptor": descriptor, "weights": weights}
