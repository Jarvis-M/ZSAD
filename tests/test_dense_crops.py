import pytest
import torch
from torch.nn import functional as F

from cvrpm.crops import paired_random_crop, project_tiles, tile_boxes


def _fixture(height=12, width=16):
    images = torch.arange(2 * 3 * height * width, dtype=torch.float32).reshape(2, 3, height, width)
    masks = torch.zeros(2, 1, height, width)
    masks[1, :, 2:6, 3:8] = .3
    return images, masks


def test_paired_crop_preserves_geometry_and_soft_masks():
    images, masks = _fixture()
    cropped, annotations, boxes = paired_random_crop(images, masks, .625, torch.Generator().manual_seed(9))
    assert cropped.shape == images.shape and annotations.shape == masks.shape
    assert boxes.shape == (2, 4) and boxes.dtype == torch.long and boxes.device.type == "cpu"
    for index, (y0, x0, y1, x1) in enumerate(boxes.tolist()):
        expected_image = F.interpolate(images[index:index + 1, :, y0:y1, x0:x1], images.shape[-2:], mode="bilinear", align_corners=False)
        expected_mask = F.interpolate(masks[index:index + 1, :, y0:y1, x0:x1], images.shape[-2:], mode="nearest")
        assert torch.equal(cropped[index:index + 1], expected_image)
        assert torch.equal(annotations[index:index + 1], expected_mask)
    assert set(annotations.unique().tolist()).issubset(set(masks.unique().tolist()))


@pytest.mark.parametrize("point", [(0, 0), (0, 10), (8, 0), (8, 10), (4, 5)])
def test_foreground_crop_includes_chosen_pixel_at_image_boundaries(point):
    images = torch.zeros(1, 3, 9, 11)
    masks = torch.zeros(1, 1, 9, 11)
    masks[0, 0, point[0], point[1]] = .01
    # The first draw of this local generator selects the foreground branch.
    _, cropped_mask, boxes = paired_random_crop(images, masks, .4, torch.Generator().manual_seed(0))
    y0, x0, y1, x1 = boxes[0].tolist()
    assert 0 <= y0 <= point[0] < y1 <= 9
    assert 0 <= x0 <= point[1] < x1 <= 11
    assert cropped_mask.count_nonzero() > 0


def test_crop_rng_is_reproducible_and_never_changes_global_rng():
    images, masks = _fixture()
    before = torch.get_rng_state().clone()
    first = paired_random_crop(images, masks, generator=torch.Generator().manual_seed(88))
    second = paired_random_crop(images, masks, generator=torch.Generator().manual_seed(88))
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    assert torch.equal(before, torch.get_rng_state())
    paired_random_crop(images, masks, generator=None)
    assert torch.equal(before, torch.get_rng_state())


def test_full_ratio_and_boolean_mask_are_identity():
    images, masks = _fixture()
    boolean_masks = masks != 0
    cropped, annotations, boxes = paired_random_crop(images, boolean_masks, 1., torch.Generator().manual_seed(5))
    assert torch.equal(cropped, images)
    assert torch.equal(annotations, boolean_masks)
    assert boxes.tolist() == [[0, 0, 12, 16], [0, 0, 12, 16]]


@pytest.mark.parametrize("size", [(1, 1), (1, 9), (2, 2), (7, 11), (512, 512), (513, 379)])
def test_corner_tiles_cover_default_geometry_without_duplicates(size):
    height, width = size
    boxes = tile_boxes(height, width)
    assert len(boxes) == len(set(boxes)) <= 4
    coverage = torch.zeros(height, width)
    for y0, x0, y1, x1 in boxes:
        assert 0 <= y0 < y1 <= height and 0 <= x0 < x1 <= width
        coverage[y0:y1, x0:x1] += 1
    assert (coverage > 0).all()
    assert tile_boxes(height, width, 1.) == [(0, 0, height, width)]
    half_coverage = torch.zeros(height, width)
    for y0, x0, y1, x1 in tile_boxes(height, width, .5):
        half_coverage[y0:y1, x0:x1] += 1
    assert (half_coverage > 0).all()


@pytest.mark.parametrize("blend", [0., .5, 1.])
def test_projection_preserves_constant_scores_and_dtype(blend):
    size = (21, 17)
    boxes = tile_boxes(*size)
    tiles = [torch.full((2, 1, 2, 3), .37, dtype=torch.float64) for _ in boxes]
    global_scores = torch.full((2, 1, 4, 5), .37, dtype=torch.float64)
    projected = project_tiles(tiles, boxes, size, global_scores, blend)
    assert projected.shape == (2, 1, *size)
    assert projected.dtype == global_scores.dtype
    torch.testing.assert_close(projected, torch.full_like(projected, .37), rtol=0, atol=1e-15)


def test_projection_has_no_corner_seams_or_uncovered_holes():
    size = (23, 19)
    boxes = tile_boxes(*size)
    tiles = [torch.ones(1, 1, 3, 4) for _ in boxes]
    projected = project_tiles(tiles, boxes, size, torch.zeros(1, 1, *size), blend=1.)
    torch.testing.assert_close(projected, torch.ones_like(projected), rtol=1e-6, atol=1e-7)
    # Four unusually small corner crops cannot cover the central image. Keep
    # the untouched global score there rather than manufacturing zero scores.
    small_boxes = tile_boxes(*size, ratio=.2)
    small_tiles = [torch.full((1, 1, 2, 2), .2) for _ in small_boxes]
    fallback = project_tiles(small_tiles, small_boxes, size, torch.full((1, 1, *size), .7), blend=1.)
    assert fallback[0, 0, size[0] // 2, size[1] // 2] == .7
    assert torch.isfinite(fallback).all() and (fallback > 0).all()


def test_projection_identity_global_fallback_and_convex_mixture():
    scores = torch.linspace(0, 1, 11 * 13).reshape(1, 1, 11, 13)
    zeros = torch.zeros_like(scores)
    whole = tile_boxes(11, 13, 1.)
    torch.testing.assert_close(project_tiles([scores], whole, (11, 13), zeros, 1.), scores)
    assert torch.equal(project_tiles([], [], (11, 13), scores, .8), scores)
    boxes = tile_boxes(11, 13)
    tiles = [torch.full((1, 1, 3, 4), .8) for _ in boxes]
    torch.testing.assert_close(project_tiles(tiles, boxes, (11, 13), torch.full_like(scores, .2), .5),
                               torch.full_like(scores, .5))


def test_projection_is_differentiable_for_tiles_and_global_map():
    boxes = tile_boxes(13, 17)
    tiles = [torch.full((2, 1, 2, 3), .4, requires_grad=True) for _ in boxes]
    global_scores = torch.full((2, 1, 3, 4), .2, requires_grad=True)
    project_tiles(tiles, boxes, (13, 17), global_scores).sum().backward()
    assert all(tile.grad is not None and torch.isfinite(tile.grad).all() and tile.grad.abs().sum() > 0 for tile in tiles)
    assert torch.isfinite(global_scores.grad).all() and global_scores.grad.abs().sum() > 0


@pytest.mark.parametrize("ratio", [0, -.1, 1.1, float("nan"), True])
def test_invalid_crop_ratios_are_rejected(ratio):
    images, masks = _fixture()
    with pytest.raises(ValueError, match="ratio"):
        paired_random_crop(images, masks, ratio)
    with pytest.raises(ValueError, match="ratio"):
        tile_boxes(12, 16, ratio)


def test_invalid_alignment_and_projection_inputs_are_rejected():
    images, masks = _fixture()
    with pytest.raises(ValueError, match="aligned"):
        paired_random_crop(images, masks[:, :, :-1])
    global_scores = torch.zeros(1, 1, 4, 4)
    with pytest.raises(ValueError, match="one tensor per box"):
        project_tiles([], [(0, 0, 4, 4)], (4, 4), global_scores)
    with pytest.raises(ValueError, match="inside output_size"):
        project_tiles([global_scores], [(0, 0, 5, 4)], (4, 4), global_scores)
    with pytest.raises(ValueError, match="batch size"):
        project_tiles([torch.zeros(2, 1, 2, 2)], [(0, 0, 4, 4)], (4, 4), global_scores)
