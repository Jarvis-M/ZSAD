"""Dense segmentation scoring without changing the independent image branch.

Direct fusion mixes independently retrieved memory scores with the fine head.
Old checkpoints retain their original interval-transfer rule.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import torch
from torch.nn import functional as F

from .descriptors import validate_descriptor_schema


def _size(config):
    size = config["image_size"]
    if isinstance(size, int) and not isinstance(size, bool):
        size = (size, size)
    if not isinstance(size, (tuple, list)) or len(size) != 2 or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in size):
        raise ValueError("Dense inference requires a positive image_size or (height,width)")
    return tuple(size)


def _logits(result, key):
    value = result.get(key)
    if not isinstance(value, torch.Tensor) or value.ndim != 4 or value.shape[1] != 1 or min(value.shape) < 1:
        raise ValueError(f"{key} must have shape [B,1,H,W]")
    if not value.is_floating_point() or not torch.isfinite(value).all():
        raise FloatingPointError(f"{key} must contain finite floating-point logits")
    return value.float()


def _score(logits):
    # Same fixed ranking transform as engine.bounded_score, without importing
    # the engine while it dispatches to this module.
    return .5 + torch.atan(logits.float()) / math.pi


def _probability(value, name):
    if not isinstance(value, torch.Tensor) or not value.is_floating_point() or not torch.isfinite(value).all():
        raise FloatingPointError(f"{name} must contain finite floating-point scores")
    value = value.float()
    tolerance = 8 * torch.finfo(value.dtype).eps
    if (value < -tolerance).any() or (value > 1 + tolerance).any():
        raise ValueError(f"{name} must lie in [0,1]")
    # Repair only floating-point roundoff, never calibrate or min-max a target.
    return value.clamp(0, 1)


def _upsample(value, size):
    return F.interpolate(value.float(), size, mode="bilinear", align_corners=False)


def transfer_correction(fine_scores, coarse_scores, delta):
    """Transfer coarse retrieval changes through the remaining fine score range.

    All arguments already have the same dense shape. For positive delta use
    delta*(1-fine)/(1-coarse); for negative delta use delta*fine/coarse.
    Since -coarse <= delta <= 1-coarse, the result is a convex movement toward
    zero or one. Zero evidence leaves every fine boundary exactly unchanged.
    """
    fine = _probability(fine_scores, "fine scores")
    coarse = _probability(coarse_scores, "upsampled coarse scores")
    if fine.shape != coarse.shape or not isinstance(delta, torch.Tensor) or delta.shape != fine.shape:
        raise ValueError("Fine/coarse scores and memory correction must have identical shapes")
    if fine.device != coarse.device or delta.device != fine.device or not torch.isfinite(delta).all():
        raise ValueError("Memory correction must be finite and on the score device")
    delta = delta.float()
    upper, lower = 1 - coarse, -coarse
    tolerance = 8 * torch.finfo(fine.dtype).eps
    if (delta > upper + tolerance).any() or (delta < lower - tolerance).any():
        raise ValueError("Memory correction exceeds the available coarse score interval")
    # Separate interpolation of delta and coarse can differ by an ULP. Restore
    # their mathematical interval before divisions near the zero/one endpoints.
    delta = torch.maximum(torch.minimum(delta, upper), lower)
    epsilon = torch.finfo(fine.dtype).tiny
    upward = fine + delta.clamp_min(0) / upper.clamp_min(epsilon) * (1 - fine)
    downward = fine + delta.clamp_max(0) / coarse.clamp_min(epsilon) * fine
    return _probability(torch.where(delta >= 0, upward, downward), "dense corrected scores")


def _direct_pixel_scores(result, memory, size, fusion, blend):
    """Query on patches and combine independent scores at the output resolution."""
    embedding = result.get("embedding")
    if not isinstance(embedding, torch.Tensor) or embedding.ndim != 4 or not embedding.is_floating_point():
        raise ValueError("Direct fusion requires a pixel embedding [B,D,H,W]")
    # The unified memory API requires a head-shaped tensor. Its pure retrieval
    # mode ignores those values. No coarse logits participate in this branch.
    neutral = torch.full_like(embedding[:, :1], 0.5, dtype=torch.float32)
    retrieved, support = memory.score(embedding, neutral, fusion="memory")
    if retrieved.shape != neutral.shape or support.shape != neutral.shape:
        raise ValueError("Retrieved scores and coverage must match the embedding grid")
    retrieved = _probability(retrieved, "memory scores")
    support = _probability(support, "memory coverage")
    coverage = _probability(_upsample(support, size), "dense memory coverage")
    if fusion == "memory":
        return _probability(_upsample(retrieved, size), "dense memory scores"), coverage
    fine = _score(_upsample(_logits(result, "logits"), size))
    if fine.shape != coverage.shape:
        raise ValueError("Fine logits and memory embeddings have different batch sizes")
    # Weight before interpolation: unsupported patches cannot bleed into nearby
    # scores. Zero support leaves the fine prediction exactly unchanged.
    score = (1 - blend * coverage) * fine + blend * _upsample(support * retrieved, size)
    return _probability(score, "direct pixel scores"), coverage


@torch.no_grad()
def pixel_scores(result, memory, config, fusion):
    """Return full-resolution pixel scores and coverage, both [B,1,H,W].

    Pure memory is a refiner-independent ablation. Hybrid uses the checkpoint's
    direct score fusion or the legacy correction transfer.
    No image-classification outputs are read or modified.
    """
    if not isinstance(result, Mapping):
        raise ValueError("Dense inference requires model output fields")
    if fusion not in ("head", "memory", "hybrid"):
        raise ValueError("Dense fusion must be head, memory, or hybrid")
    size = _size(config)
    if fusion == "head":
        fine = _score(_upsample(_logits(result, "logits"), size))
        return fine, torch.zeros_like(fine)
    if memory is None:
        raise ValueError("Memory/hybrid dense inference requires a source-trained pixel memory")
    if config["evaluation"].get("pixel_fusion", "transfer") == "direct":
        return _direct_pixel_scores(result, memory, size, fusion, config["evaluation"]["blend"])
    coarse_logits = _logits(result, "coarse_logits")
    evidence = "memory_embedding" in result
    embedding = result.get("memory_embedding" if evidence else "embedding")
    if (not isinstance(embedding, torch.Tensor) or embedding.ndim != 4 or embedding.shape[0] != coarse_logits.shape[0]
            or embedding.shape[-2:] != coarse_logits.shape[-2:]):
        raise ValueError("Pixel embeddings and coarse_logits must share their batch and spatial patch grid")
    schema = result.get("descriptor_schema")
    state = getattr(memory, "state", {})
    saved_schema = state.get("descriptor_schema") if isinstance(state, dict) else None
    if evidence or schema is not None or saved_schema is not None:
        if not evidence or schema is None or saved_schema is None:
            raise ValueError("Pixel memory/query descriptor_schema or memory_embedding is missing")
        validate_descriptor_schema(schema, embedding.shape[1])
        if schema != saved_schema:
            raise ValueError("Pixel memory/query descriptor_schema mismatch: feature spaces differ")
    coarse_head = _score(coarse_logits)
    retrieved, coverage = memory.score(embedding, coarse_head, fusion=fusion, blend=config["evaluation"]["blend"])
    retrieved = _probability(retrieved, "retrieved coarse scores")
    coverage = _probability(coverage, "coarse memory coverage")
    if retrieved.shape != coarse_head.shape or coverage.shape != coarse_head.shape:
        raise ValueError("Memory scores and coverage must match coarse_logits")
    full_coverage = _probability(_upsample(coverage, size), "dense memory coverage")
    if fusion == "memory":
        return _probability(_upsample(retrieved, size), "dense memory scores"), full_coverage
    fine_logits = _logits(result, "logits")
    if fine_logits.shape[0] != coarse_logits.shape[0] or fine_logits.device != coarse_logits.device:
        raise ValueError("Dense and coarse logits must have matching batch and device")
    fine_head = _score(_upsample(fine_logits, size))
    up_coarse = _probability(_upsample(coarse_head, size), "dense coarse scores")
    up_delta = _upsample(retrieved - coarse_head, size)
    return transfer_correction(fine_head, up_coarse, up_delta), full_coverage


@torch.no_grad()
def segment_with_tiles(model, images, pixel_memory, config, fusion, global_result=None):
    """Optionally combine global and fixed-grid crop segmentation predictions.

    Tile coordinates depend only on input shape and a fixed configured ratio.
    Classification remains the caller's global result; this helper requests only
    task='segmentation' and never reads a tile label, mask, or image score.
    """
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("Tiled segmentation requires images shaped [B,3,H,W]")
    from .engine import autocast

    if global_result is None:
        with autocast(config, images.device):
            global_result = model(images, task="segmentation")
    full_scores, full_coverage = pixel_scores(global_result, pixel_memory, config, fusion)
    height, width = images.shape[-2:]
    if full_scores.shape != (len(images), 1, height, width):
        raise ValueError("Global dense prediction size must match the input image size")
    options = config["evaluation"]
    if not options.get("tile_inference", False):
        return full_scores, full_coverage
    blend = options.get("tile_blend", .5)
    if isinstance(blend, bool) or not isinstance(blend, (int, float)) or not math.isfinite(blend) or not 0 <= blend <= 1:
        raise ValueError("evaluation.tile_blend must lie in [0,1]")
    if blend == 0:
        return full_scores, full_coverage
    from .crops import project_tiles, tile_boxes

    boxes = tile_boxes(height, width, ratio=options.get("tile_ratio", .625))
    tile_scores, tile_coverage = [], []
    for y0, x0, y1, x1 in boxes:
        tile = _upsample(images[..., y0:y1, x0:x1], (height, width))
        with autocast(config, images.device):
            output = model(tile, task="segmentation")
        score, coverage = pixel_scores(output, pixel_memory, config, fusion)
        tile_scores.append(score)
        tile_coverage.append(coverage)
    projected = project_tiles(tile_scores, boxes, (height, width), full_scores, blend=blend)
    coverage = project_tiles(tile_coverage, boxes, (height, width), full_coverage, blend=blend)
    return _probability(projected, "tiled dense scores"), _probability(coverage, "tiled memory coverage")
