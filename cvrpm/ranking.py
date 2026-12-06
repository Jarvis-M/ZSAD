"""Region-equal source supervision against the hardest normal prediction tail.

Connected components are obtained from real masks on CPU. Only integer indices
return to the prediction device, so all selected prediction values keep their
autograd path. No target data, labels, RNG or model state are involved.
"""
from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional as F


def _fraction(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError(f"{name} must be finite and in (0,1]")
    return float(value)


def _inputs(logits, masks):
    if not isinstance(logits, torch.Tensor) or logits.ndim != 4 or logits.shape[1] != 1 or min(logits.shape) < 1:
        raise ValueError("logits must have nonempty shape [B,1,H,W]")
    if not logits.is_floating_point() or not torch.isfinite(logits).all():
        raise ValueError("logits must be finite floating-point predictions")
    if not isinstance(masks, torch.Tensor) or masks.shape != logits.shape:
        raise ValueError("masks must have the same [B,1,H,W] shape as logits")
    if not torch.isfinite(masks).all() or not ((masks == 0) | (masks == 1)).all():
        raise ValueError("Real region masks must contain only binary zero/one labels")
    return logits.float(), masks.detach().to(device=logits.device, dtype=torch.bool)


def _normal_tail(logits, foreground, fraction):
    values = logits[~foreground]
    if not len(values):
        return None
    count = max(1, math.ceil(len(values) * fraction))
    return values.topk(count, largest=True).values


def _selected_region_indices(foreground, maximum):
    """Yield per-region image-local flattened indices, including tiny regions.

    Sort regions by (area, component ID), then sample uniformly over this sorted
    list if capped. The smallest and largest are retained for limits >=2; a
    one-region budget retains the smallest. No random stream is consumed.
    """
    labels, count = ndimage.label(foreground, structure=np.ones((3, 3), dtype=bool))
    if not count:
        return
    positive = np.flatnonzero(labels.reshape(-1))
    identities = labels.reshape(-1)[positive]
    grouped_order = np.argsort(identities, kind="stable")
    grouped = positive[grouped_order]
    sizes = np.bincount(identities, minlength=count + 1)[1:]
    offsets = np.r_[0, np.cumsum(sizes)]
    selected = np.arange(count)
    if count > maximum:
        area_order = np.argsort(sizes, kind="stable")
        quantiles = np.linspace(0, count - 1, num=maximum, dtype=np.int64)
        selected = area_order[quantiles]
    for identity in selected:
        yield grouped[offsets[identity]:offsets[identity + 1]]


def region_ranking_loss(logits, masks, margin=1., hard_fraction=.01,
                        positive_fraction=.25, max_regions_per_image=64):
    """Rank every selected GT region above the batch's hard normal tail.

    Each region contributes ``softplus(margin + mean(top normal logits) -
    mean(bottom region logits))`` with equal weight, regardless of its area.
    Missing positive regions or normal pixels produce a differentiable zero.
    Computation on predictions and the returned scalar use FP32.
    """
    hard_fraction = _fraction(hard_fraction, "hard_fraction")
    positive_fraction = _fraction(positive_fraction, "positive_fraction")
    if isinstance(margin, bool) or not isinstance(margin, Real) or not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be finite and nonnegative")
    if isinstance(max_regions_per_image, bool) or not isinstance(max_regions_per_image, Integral) or max_regions_per_image < 1:
        raise ValueError("max_regions_per_image must be a positive integer")
    predictions, foreground = _inputs(logits, masks)
    zero = predictions.sum() * 0
    normal_values = _normal_tail(predictions, foreground, hard_fraction)
    if normal_values is None or not foreground.any():
        return zero
    normal = normal_values.mean()
    losses = []
    masks_cpu = foreground[:, 0].cpu().numpy()
    for index, binary_mask in enumerate(masks_cpu):
        image = predictions[index, 0].reshape(-1)
        for indices in _selected_region_indices(binary_mask, int(max_regions_per_image)):
            selected = image[torch.as_tensor(indices, dtype=torch.long, device=predictions.device)]
            count = max(1, math.ceil(len(selected) * positive_fraction))
            positive = selected.topk(count, largest=False).values.mean()
            losses.append(F.softplus(float(margin) + normal - positive))
    return torch.stack(losses).mean() if losses else zero


def normal_tail_loss(logits, masks, hard_fraction=.01):
    """Normal-label BCE on only the highest normal logits; valid without lesions."""
    fraction = _fraction(hard_fraction, "hard_fraction")
    predictions, foreground = _inputs(logits, masks)
    tail = _normal_tail(predictions, foreground, fraction)
    return F.softplus(tail).mean() if tail is not None else predictions.sum() * 0
