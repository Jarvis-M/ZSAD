"""Dense detail preservation, source crop identities and label-free tile scores."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from cvrpm.data import Sample
from cvrpm.dense_cache import extract_dense_train_cache
from cvrpm.dense_inference import pixel_scores, segment_with_tiles, transfer_correction
from cvrpm.memory import DualMemory, knn_distance


def config(size=32):
    return {"image_size": size, "seed": 19, "device": "cpu", "num_workers": 0,
            "training": {"amp": False, "crop_ratio": .625},
            "memory": {"crop_views": 1, "patches_per_image": 16, "cache_per_category_per_label": 128,
                       "normal_max_coverage": .05, "anomaly_min_coverage": .5, "bank_size": 8,
                       "knn": 1, "coreset_candidates_per_category": 16, "calibration_samples": 32,
                       "strategy": "routed", "query_chunk_size": 8, "route_topk": 2},
            "evaluation": {"blend": .5, "tile_inference": False, "tile_ratio": .625, "tile_blend": .5}}


class Memory:
    def __init__(self, target=None):
        self.target = target
        self.calls = []

    def score(self, embedding, head, fusion, blend):
        self.calls.append((embedding.shape, head.shape, fusion, blend))
        if self.target is None:
            return head.clone(), torch.zeros_like(head)
        target = self.target.to(head).expand_as(head)
        return (target if fusion == "memory" else head + blend * (target - head)), torch.ones_like(head)


def outputs():
    generator = torch.Generator().manual_seed(7)
    return {"logits": torch.randn(2, 1, 8, 8, generator=generator) * 3,
            "coarse_logits": torch.randn(2, 1, 2, 2, generator=generator),
            "embedding": torch.randn(2, 4, 2, 2, generator=generator),
            "image_logits": torch.tensor([-10., 10.]), "image_embedding": torch.randn(2, 8, generator=generator)}


def test_zero_memory_correction_is_exactly_the_full_resolution_head():
    result = outputs()
    head, _ = pixel_scores(result, None, config(), "head")
    hybrid, coverage = pixel_scores(result, Memory(), config(), "hybrid")
    torch.testing.assert_close(hybrid, head, atol=0, rtol=0)
    assert not coverage.any() and hybrid.shape == (2, 1, 32, 32)
    expected = .5 + torch.atan(F.interpolate(result["logits"], (32, 32), mode="bilinear", align_corners=False)) / math.pi
    torch.testing.assert_close(head, expected, atol=0, rtol=0)


def test_equal_fine_and_coarse_scores_recover_the_retrieved_scores():
    coarse = torch.tensor([[[[0., .01, .2, .5, .99, 1.]]]])
    retrieved = torch.tensor([[[[.2, 0., .9, .1, 1., .4]]]])
    actual = transfer_correction(coarse, coarse, retrieved - coarse)
    torch.testing.assert_close(actual, retrieved, atol=6e-8, rtol=1e-6)


def test_interval_transfer_stays_finite_at_zero_and_one():
    coarse = torch.tensor([[[[0., 0., 1., 1., 1e-8, 1 - 1e-7]]]])
    retrieved = torch.tensor([[[[0., 1., 0., 1., 0., 1.]]]])
    for fine in (torch.zeros_like(coarse), torch.ones_like(coarse), torch.full_like(coarse, .4)):
        result = transfer_correction(fine, coarse, retrieved - coarse)
        assert torch.isfinite(result).all() and ((result >= 0) & (result <= 1)).all()
    torch.testing.assert_close(transfer_correction(coarse, coarse, retrieved - coarse), retrieved, atol=1e-7, rtol=1e-6)


def test_transfer_rejects_real_out_of_bounds_memory_instead_of_clipping_it():
    fine = torch.full((1, 1, 2, 2), .8)
    with pytest.raises(ValueError, match="available coarse"):
        transfer_correction(fine, torch.full_like(fine, .9), torch.full_like(fine, .2))
    with pytest.raises(ValueError, match=r"\[0,1\]"):
        transfer_correction(fine * 2, fine, fine * 0)


def test_nonzero_hybrid_correction_preserves_ordered_fine_boundaries():
    fine = torch.tensor([[[[.1, .2, .5, .8, .9]]]])
    coarse = torch.full_like(fine, .5)
    for delta in (torch.full_like(fine, .25), torch.full_like(fine, -.25)):
        actual = transfer_correction(fine, coarse, delta)
        assert (actual.diff() > 0).all()
        assert actual.min() >= 0 and actual.max() <= 1


def test_pure_memory_never_uses_dense_refiner_or_classification_outputs():
    result = outputs()
    original = copy.deepcopy(result)
    bank = Memory(torch.tensor([[[[.1, .9], [.3, .7]]]]))
    expected, _ = pixel_scores(result, bank, config(), "memory")
    result["logits"].fill_(float("nan"))
    result["image_logits"].fill_(12345)
    result["image_embedding"].zero_()
    actual, _ = pixel_scores(result, bank, config(), "memory")
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert all(call[1] == (2, 1, 2, 2) for call in bank.calls)
    # In hybrid/head modes the image outputs are equally irrelevant.
    original_head, _ = pixel_scores(original, bank, config(), "hybrid")
    original["image_logits"].neg_()
    original["image_embedding"].add_(100)
    changed, _ = pixel_scores(original, bank, config(), "hybrid")
    torch.testing.assert_close(changed, original_head, atol=0, rtol=0)


def test_hybrid_with_zero_blend_recovers_head_without_interpolation_mismatch():
    values = config()
    values["evaluation"]["blend"] = 0.
    result = outputs()
    bank = Memory(torch.full((1, 1, 2, 2), .9))
    head, _ = pixel_scores(result, None, values, "head")
    hybrid, _ = pixel_scores(result, bank, values, "hybrid")
    torch.testing.assert_close(hybrid, head, atol=0, rtol=0)


class TileModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, images, task=None):
        self.calls.append(task)
        assert task == "segmentation"
        return {"logits": F.avg_pool2d(images[:, :1], 4), "coarse_logits": F.avg_pool2d(images[:, :1], 16),
                "embedding": F.avg_pool2d(images[:, :2], 16)}


def test_optional_tiles_are_label_free_and_do_not_run_image_classification():
    values = config()
    values["evaluation"]["tile_inference"] = True
    images = torch.full((2, 3, 32, 32), .25)
    model = TileModel()
    global_result = model(images, task="segmentation")
    global_result["image_logits"] = torch.tensor([-2., 2.])
    original_image_scores = global_result["image_logits"].clone()
    model.calls.clear()
    expected, _ = pixel_scores(global_result, None, values, "head")
    maps, coverage = segment_with_tiles(model, images, None, values, "head", global_result=global_result)
    assert model.calls == ["segmentation"] * 4
    torch.testing.assert_close(maps, expected, atol=1e-7, rtol=1e-6)
    assert coverage.shape == maps.shape == (2, 1, 32, 32) and not coverage.any()
    assert torch.equal(global_result["image_logits"], original_image_scores)
    model.calls.clear()
    values["evaluation"]["tile_blend"] = 0.
    zero, _ = segment_with_tiles(model, images, None, values, "head", global_result=global_result)
    assert not model.calls
    torch.testing.assert_close(zero, expected, atol=0, rtol=0)


def test_disabled_tiles_do_one_segmentation_pass_only_when_global_result_absent():
    values, model = config(), TileModel()
    image = torch.randn(1, 3, 32, 32)
    maps, _ = segment_with_tiles(model, image, None, values, "head")
    assert model.calls == ["segmentation"] and maps.shape == (1, 1, 32, 32)


class FeatureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, images, task=None):
        self.calls.append(task)
        assert task == "embedding", "Crop memories must not call the image branch"
        return {"embedding": F.adaptive_avg_pool2d(images[:, :2], (2, 2))}


def source_batch():
    samples = [Sample(Path(f"source_{index}.png"), Path(f"mask_{index}.png") if index % 4 >= 2 else None,
                      int(index % 4 >= 2), "a" if index < 4 else "b", "VisA", "train") for index in range(8)]
    images = torch.zeros(8, 3, 32, 32)
    images[:, 0] = torch.arange(1, 9)[:, None, None] / 10
    masks = torch.zeros(8, 1, 32, 32)
    masks[[2, 3, 6, 7], :, 3:5, 3:5] = 1
    images[:, 1:2] = masks
    return samples, {"image": images, "mask": masks, "label": torch.tensor([sample.label for sample in samples]),
                     "index": torch.arange(8), "pixel_valid": torch.ones(8, dtype=torch.bool)}


def test_source_crop_cache_is_reproducible_keeps_ids_and_does_not_touch_global_rng(monkeypatch):
    import cvrpm.engine as legacy

    values = config()
    samples, batch = source_batch()
    monkeypatch.setattr(legacy, "loader", lambda *_args, **_kwargs: [batch])
    model = FeatureModel()
    before = torch.get_rng_state().clone()
    first = extract_dense_train_cache(model, samples, values, "cpu")
    assert torch.equal(before, torch.get_rng_state())
    second = extract_dense_train_cache(model, samples, values, "cpu")
    for name in ("embeddings", "labels", "image_ids", "categories"):
        torch.testing.assert_close(first[name], second[name], atol=0, rtol=0)
    assert model.calls == ["embedding"] * 4
    assert first["source_image_count"] == 8 and first["source_views"] == 16 and first["crop_views"] == 1
    assert set(first["image_ids"].tolist()) == set(range(8))
    torch.testing.assert_close(first["embeddings"][:, 0].float(), (first["image_ids"].float() + 1) / 10, atol=3e-4, rtol=1e-3)
    for label, image_id, category in zip(first["labels"].tolist(), first["image_ids"].tolist(), first["categories"].tolist()):
        assert category == (0 if image_id < 4 else 1)
        if label == 1:
            assert samples[image_id].label == 1
    assert first["tiny_positive_fallbacks"] >= 4 and "TRAIN only" in first["source"]
    # Every crop view retains the same exclusion ID as its full source image.
    own = first["image_ids"] == 0
    distance = knn_distance(first["embeddings"][own][:1].float(), first["embeddings"][own].float(),
                            query_ids=torch.tensor([0]), prototype_ids=first["image_ids"][own])
    assert torch.isinf(distance).all()


def test_source_crop_views_do_not_expand_prototype_or_reservoir_capacity(monkeypatch):
    import cvrpm.engine as legacy

    values = config()
    values["memory"].update(crop_views=3, cache_per_category_per_label=2, bank_size=4)
    samples, batch = source_batch()
    monkeypatch.setattr(legacy, "loader", lambda *_args, **_kwargs: [batch])
    cache = extract_dense_train_cache(FeatureModel(), samples, values, "cpu")
    for category in cache["categories"].unique():
        for label in (0, 1):
            assert ((cache["categories"] == category) & (cache["labels"] == label)).sum() <= 2
    bank = DualMemory.build(None, cache, values["memory"], "cpu")
    assert len(bank.state["normal"]) <= 4 and len(bank.state["anomaly"]) <= 4


def test_source_cache_tiny_foreground_is_not_mislabelled_as_normal(monkeypatch):
    import cvrpm.engine as legacy

    values = config()
    values["memory"]["crop_views"] = 0
    samples, batch = source_batch()
    monkeypatch.setattr(legacy, "loader", lambda *_args, **_kwargs: [batch])
    cache = extract_dense_train_cache(FeatureModel(), samples, values, "cpu")
    assert cache["tiny_positive_fallbacks"] == 4
    assert (cache["embeddings"][cache["labels"] == 0, 1] == 0).all()
    assert (cache["embeddings"][cache["labels"] == 1, 1] > 0).all()


def test_dense_source_cache_rejects_target_records_before_any_forward():
    values, model = config(), FeatureModel()
    samples, _batch = source_batch()
    first = samples[0]
    samples[0] = Sample(first.path, first.mask_path, first.label, first.category, first.dataset, "test")
    with pytest.raises(ValueError, match="TRAIN"):
        extract_dense_train_cache(model, samples, values, "cpu")
    assert not model.calls
