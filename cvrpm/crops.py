"""Aligned source-training crops and label-free overlapping score projection.

Only ``paired_random_crop`` reads masks. Tile geometry and projection use no
labels, foreground statistics, or target-domain calibration.
"""
from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F


Box = tuple[int, int, int, int]


def _positive_size(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _ratio(value) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError("ratio must be finite and in (0, 1]")
    return float(value)


def _crop_shape(height: int, width: int, ratio: float) -> tuple[int, int]:
    # Rounding upward guarantees two edge-aligned crops span odd dimensions
    # whenever ratio >= .5, rather than leaving a central one-pixel gap.
    return max(1, min(height, math.ceil(height * ratio))), max(1, min(width, math.ceil(width * ratio)))


def _cpu_generator(generator: torch.Generator | None) -> torch.Generator:
    if generator is None:
        generator = torch.Generator(device="cpu")
        # Seed this independent RNG from system entropy, never torch's global
        # RNG. Pass an explicit seeded generator for reproducible training.
        generator.seed()
    if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
        raise ValueError("generator must be a CPU torch.Generator")
    return generator


def _randint(low: int, high: int, generator: torch.Generator) -> int:
    """Draw from an inclusive integer range using only the caller's CPU RNG."""
    return int(torch.randint(low, high + 1, (), generator=generator, device="cpu"))


def paired_random_crop(images: Tensor, masks: Tensor, ratio: float = .625,
                       generator: torch.Generator | None = None) -> tuple[Tensor, Tensor, Tensor]:
    """Crop aligned TRAIN images/masks and resize each back to the input size.

    With probability .5 an annotated image selects a random nonzero mask
    pixel, then a uniformly positioned valid crop containing that pixel. The
    remaining crops, including all normal images, are uniform over the image.
    Images use bilinear and masks use nearest-neighbor resizing. Returned
    ``boxes`` are CPU int64 ``[B,4]`` coordinates ``(y0,x0,y1,x1)``, where the
    final two coordinates are exclusive. Global torch RNG state is untouched.
    """
    if not isinstance(images, Tensor) or images.ndim != 4 or min(images.shape) < 1:
        raise ValueError("images must have nonempty BCHW shape")
    if not isinstance(masks, Tensor) or masks.ndim != 4 or masks.shape != (images.shape[0], 1, *images.shape[-2:]):
        raise ValueError("masks must have aligned [B,1,H,W] shape")
    ratio = _ratio(ratio)
    generator = _cpu_generator(generator)
    height, width = images.shape[-2:]
    crop_height, crop_width = _crop_shape(height, width, ratio)
    cropped_images, cropped_masks, boxes = [], [], []
    for index in range(len(images)):
        foreground = torch.nonzero(masks[index, 0].detach().to("cpu") != 0, as_tuple=False)
        choose_foreground = bool(len(foreground)) and float(torch.rand((), generator=generator, device="cpu")) < .5
        if choose_foreground:
            y, x = foreground[_randint(0, len(foreground) - 1, generator)].tolist()
            y0 = _randint(max(0, y - crop_height + 1), min(y, height - crop_height), generator)
            x0 = _randint(max(0, x - crop_width + 1), min(x, width - crop_width), generator)
        else:
            y0 = _randint(0, height - crop_height, generator)
            x0 = _randint(0, width - crop_width, generator)
        y1, x1 = y0 + crop_height, x0 + crop_width
        boxes.append((y0, x0, y1, x1))
        cropped_images.append(F.interpolate(images[index:index + 1, :, y0:y1, x0:x1],
                                             size=(height, width), mode="bilinear", align_corners=False))
        original_mask = masks[index:index + 1, :, y0:y1, x0:x1]
        resize_mask = original_mask if original_mask.is_floating_point() else original_mask.float()
        cropped_masks.append(F.interpolate(resize_mask, size=(height, width), mode="nearest").to(masks.dtype))
    return torch.cat(cropped_images), torch.cat(cropped_masks), torch.tensor(boxes, dtype=torch.long, device="cpu")


def tile_boxes(height: int, width: int, ratio: float = .625) -> list[Box]:
    """Return unique corner crops, in top-left, top-right, bottom-left order.

    Ratios at least .5 cover the whole image. Smaller ratios leave a central
    area for ``project_tiles`` to fill from the unchanged global prediction.
    Every image edge/corner is included, even for one-pixel dimensions.
    """
    height, width, ratio = _positive_size(height, "height"), _positive_size(width, "width"), _ratio(ratio)
    crop_height, crop_width = _crop_shape(height, width, ratio)
    return list(dict.fromkeys(
        (y0, x0, y0 + crop_height, x0 + crop_width)
        for y0 in (0, height - crop_height) for x0 in (0, width - crop_width)
    ))


def _score_tensor(scores: Tensor, name: str, batch: int | None = None) -> None:
    if (not isinstance(scores, Tensor) or scores.ndim != 4 or scores.shape[1] != 1
            or min(scores.shape) < 1 or not scores.is_floating_point()):
        raise ValueError(f"{name} must have nonempty floating-point [B,1,H,W] shape")
    if batch is not None and scores.shape[0] != batch:
        raise ValueError(f"{name} batch size must match global_scores")


def _box_coordinates(box, height: int, width: int) -> Box:
    if isinstance(box, Tensor):
        box = box.detach().cpu().tolist()
    if len(box) != 4 or any(isinstance(value, bool) or not isinstance(value, Integral) for value in box):
        raise ValueError("Each tile box must contain four integer coordinates")
    y0, x0, y1, x1 = (int(value) for value in box)
    if not 0 <= y0 < y1 <= height or not 0 <= x0 < x1 <= width:
        raise ValueError("Tile box must lie inside output_size with positive height and width")
    return y0, x0, y1, x1


def project_tiles(tile_scores: Sequence[Tensor], boxes: Sequence[Box], output_size: tuple[int, int],
                  global_scores: Tensor, blend: float = .5) -> Tensor:
    """Project crop scores with positive Hann weights and blend with global.

    Each tile is ``[B,1,h,w]`` and has one common image-space box for the batch.
    The overlap average divides by actual coverage weights, preserving constant
    scores. Uncovered locations retain the global prediction. ``blend=0`` is
    global-only; ``blend=1`` uses tiles wherever covered. All operations remain
    differentiable, and output device/dtype match ``global_scores``.
    """
    if len(output_size) != 2:
        raise ValueError("output_size must be (height, width)")
    height, width = (_positive_size(value, "output_size") for value in output_size)
    if isinstance(blend, bool) or not isinstance(blend, Real) or not math.isfinite(blend) or not 0 <= blend <= 1:
        raise ValueError("blend must be finite and in [0,1]")
    if isinstance(tile_scores, Tensor) or len(tile_scores) != len(boxes):
        raise ValueError("tile_scores must be a sequence with one tensor per box")
    _score_tensor(global_scores, "global_scores")
    # Accumulating overlap weights in float32 prevents half-precision summation
    # from changing the mixture solely because the number of overlaps differs.
    compute_dtype = torch.float64 if global_scores.dtype == torch.float64 else torch.float32
    global_map = F.interpolate(global_scores.to(dtype=compute_dtype), size=(height, width),
                               mode="bilinear", align_corners=False)
    if not tile_scores:
        return global_map.to(dtype=global_scores.dtype)
    weighted = torch.zeros_like(global_map)
    coverage = global_map.new_zeros((1, 1, height, width))
    for index, (scores, box) in enumerate(zip(tile_scores, boxes)):
        _score_tensor(scores, f"tile_scores[{index}]", batch=global_scores.shape[0])
        if scores.device != global_scores.device:
            raise ValueError("Tile scores and global_scores must be on the same device")
        y0, x0, y1, x1 = _box_coordinates(box, height, width)
        crop_height, crop_width = y1 - y0, x1 - x0
        resized = F.interpolate(scores.to(dtype=compute_dtype), size=(crop_height, crop_width),
                                mode="bilinear", align_corners=False)
        wy = torch.hann_window(crop_height, periodic=False, device=scores.device, dtype=compute_dtype)
        wx = torch.hann_window(crop_width, periodic=False, device=scores.device, dtype=compute_dtype)
        window = (wy[:, None] * wx[None, :]).clamp_min(.05)[None, None]
        padding = (x0, width - x1, y0, height - y1)
        weighted = weighted + F.pad(resized * window, padding)
        coverage = coverage + F.pad(window, padding)
    tile_map = weighted / coverage.clamp_min(torch.finfo(compute_dtype).tiny)
    tile_map = torch.where(coverage > 0, tile_map, global_map)
    return ((1 - blend) * global_map + blend * tile_map).to(dtype=global_scores.dtype)
