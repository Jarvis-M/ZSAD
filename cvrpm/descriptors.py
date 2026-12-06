"""Frozen, reproducible geometry anchors for source feature-memory retrieval."""
from __future__ import annotations

import math
from numbers import Integral, Real

import torch
from torch import nn
from torch.nn import functional as F


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def validate_descriptor_schema(schema, feature_dim):
    """Validate small, ordinary metadata describing a fixed feature space.

    Legacy memories have no schema. New spaces must identify their dimension
    explicitly; every other field is retained for exact source/query matching.
    Tensors and mutable model state never belong in this metadata.
    """
    feature_dim = _positive_int(feature_dim, "descriptor feature_dim")
    if not isinstance(schema, dict) or not schema:
        raise ValueError("descriptor_schema must be a nonempty metadata dictionary")
    if _positive_int(schema.get("feature_dim"), "descriptor_schema feature_dim") != feature_dim:
        raise ValueError("descriptor_schema feature_dim does not match its embeddings")

    def check(value, depth=0):
        if depth > 8:
            raise ValueError("descriptor_schema metadata is nested too deeply")
        if value is None or isinstance(value, (str, bool, Integral)):
            return
        if isinstance(value, Real):
            if not math.isfinite(value):
                raise ValueError("descriptor_schema numbers must be finite")
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                check(item, depth + 1)
            return
        if isinstance(value, dict) and all(isinstance(key, str) for key in value):
            for item in value.values():
                check(item, depth + 1)
            return
        raise ValueError("descriptor_schema must contain only ordinary metadata values")

    check(schema)
    return schema


def _neighbor_difference(features, kernel):
    """Difference from valid neighbors, excluding both center and padding."""
    count = F.avg_pool2d(torch.ones_like(features[:, :1]), kernel, stride=1,
                         padding=kernel // 2, divisor_override=1) - 1
    total = F.avg_pool2d(features, kernel, stride=1, padding=kernel // 2,
                         divisor_override=1) - features
    difference = features - total / count.clamp_min(1)
    return torch.where(count > 0, difference, torch.zeros_like(difference))


class FrozenGeometryMemory(nn.Module):
    """Join learned descriptors with native DINO appearance and relations.

    Fixed Gaussian projections are buffers initialized with a private CPU RNG.
    The native path is detached even if callers accidentally pass adapted or
    differentiable tokens. Callers supply adapt=False pretrained patch tokens.
    """

    def __init__(self, feature_dim, projection_dim=128, relation_dim=64, seed=1729,
                 learned_dim=256):
        super().__init__()
        self.input_dim = _positive_int(feature_dim, "feature_dim")
        self.projection_dim = _positive_int(projection_dim, "projection_dim")
        self.relation_dim = _positive_int(relation_dim, "relation_dim")
        self.learned_dim = _positive_int(learned_dim, "learned_dim")
        if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2 ** 63:
            raise ValueError("Projection seed must be an integer in [0,2**63)")
        self.seed = int(seed)
        self.feature_dim = self.learned_dim + self.projection_dim + 2 * self.relation_dim
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        for name, width in (("native_projection", self.projection_dim),
                            ("relation3_projection", self.relation_dim),
                            ("relation5_projection", self.relation_dim)):
            projection = torch.randn(width, self.input_dim, 1, 1, generator=generator) / math.sqrt(width)
            self.register_buffer(name, projection)

    def schema(self):
        return {"family": "frozen_geometry_memory", "version": 1,
                "feature_dim": self.feature_dim, "input_dim": self.input_dim,
                "learned_dim": self.learned_dim, "native_dim": self.projection_dim,
                "relation_dim": self.relation_dim, "projection_seed": self.seed,
                "projection_distribution": "gaussian",
                "layer_aggregation": "unit_normalized_equal_mean",
                "relation_kernels": [3, 5], "relation_center_excluded": True,
                "block_weights": [.5, .25, .125, .125],
                "normalization": "unit_per_block_then_joint"}

    def forward(self, learned, raw_patches):
        if (not isinstance(learned, torch.Tensor) or learned.ndim != 4 or
                learned.shape[1] != self.learned_dim or min(learned.shape) < 1):
            raise ValueError(f"Learned descriptors must have shape [B,{self.learned_dim},H,W]")
        if (not isinstance(raw_patches, torch.Tensor) or raw_patches.ndim != 4 or
                raw_patches.shape[0] != len(learned) or raw_patches.shape[1] < 1 or
                raw_patches.shape[2] != learned.shape[-2] * learned.shape[-1] or
                raw_patches.shape[3] != self.input_dim):
            raise ValueError(f"Native patch tokens must have shape [B,L,H*W,{self.input_dim}]")
        if learned.device != raw_patches.device or learned.device != self.native_projection.device:
            raise ValueError("Learned/native descriptors and geometry projections must share a device")
        if (not learned.is_floating_point() or not raw_patches.is_floating_point() or
                not torch.isfinite(learned).all() or not torch.isfinite(raw_patches).all()):
            raise ValueError("Memory descriptors require finite floating-point features")
        with torch.autocast(device_type=learned.device.type, enabled=False):
            learned_block = F.normalize(learned.float(), dim=1, eps=1e-6)
            with torch.no_grad():
                native = F.normalize(raw_patches.detach().float(), dim=-1, eps=1e-6).mean(1)
                native = native.transpose(1, 2).reshape(len(learned), self.input_dim, *learned.shape[-2:])
                geometry = [F.conv2d(native, self.native_projection.float()),
                            F.conv2d(_neighbor_difference(native, 3), self.relation3_projection.float()),
                            F.conv2d(_neighbor_difference(native, 5), self.relation5_projection.float())]
                geometry = [F.normalize(value, dim=1, eps=1e-6) for value in geometry]
            blocks = [learned_block, *geometry]
            weighted = [math.sqrt(weight) * block for weight, block in zip((.5, .25, .125, .125), blocks)]
            return F.normalize(torch.cat(weighted, dim=1), dim=1, eps=1e-6)
