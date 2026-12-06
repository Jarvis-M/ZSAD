"""Routed same-category evidence, source-only support and independent images."""
from __future__ import annotations

import copy
import math

import pytest
import torch

from cvrpm.memory import DualMemory


def options(**changes):
    values = {"bank_size": 8, "knn": 1, "coreset_candidates_per_category": 32,
              "calibration_samples": 8, "strategy": "routed", "query_chunk_size": 256, "route_topk": 2}
    values.update(changes)
    return values


def cache():
    return {"embeddings": torch.tensor([[0., 0.], [.1, 0.], [1., 0.], [1.1, 0.],
                                         [3., 0.], [3.1, 0.], [4., 0.], [4.1, 0.]]),
            "labels": torch.tensor([0, 0, 1, 1, 0, 0, 1, 1]),
            "image_ids": torch.arange(8), "categories": torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]),
            "source": "VisA 2cls_highshot TRAIN only"}


def memory(**changes):
    return DualMemory.build(None, cache(), options(**changes), "cpu", seed=7)


def query(values):
    return torch.tensor(values, dtype=torch.float32).reshape(1, 1, 1, -1).repeat(1, 2, 1, 1) * torch.tensor([1., 0.]).reshape(1, 2, 1, 1)


def test_category_calibration_uses_own_banks_and_excludes_source_image():
    bank = memory()
    assert bank.state["memory_version"] == 3 and bank.strategy == "routed"
    assert bank.state["source_category_ids"] == [0, 1]
    assert bank.calibration["source_only"] and bank.calibration["exclude_same_image"]
    assert bank.calibration["samples"] == 8 and bank.calibration["supported_categories"] == 2
    for values in bank.state["category_calibration"]:
        assert values["supported"] and values["normal_queries"] == values["anomaly_queries"] == 2
        # Every same-class other-image nearest neighbor is exactly 0.1 away.
        # A self match would instead make both support radii zero.
        assert values["normal_radius"] == pytest.approx(.1, abs=1e-6)
        assert values["anomaly_radius"] == pytest.approx(.1, abs=1e-6)
        assert values["margin_center"] == pytest.approx(-.05, abs=1e-6)
        assert values["source_quality"] > .99


def test_routing_prevents_other_categories_anomaly_keys_from_driving_normal_score():
    data = cache()
    data["embeddings"] = torch.tensor([[0., 0.], [.1, 0.], [10., 0.], [10.1, 0.],
                                        [9., 0.], [9.1, 0.], [.21, 0.], [.31, 0.]])
    routed = DualMemory.build(None, data, options(route_topk=1), "cpu")
    global_bank = DualMemory.build(None, data, options(strategy="global"), "cpu")
    embedding, head = query([.2]), torch.tensor([[[[.8]]]])
    global_score, _ = global_bank.score(embedding, head, fusion="memory")
    routed_score, _ = routed.score(embedding, head, fusion="memory")
    assert global_score.item() > .5
    assert routed_score.item() < .5


def test_top_two_routes_are_normalized_in_each_sources_margin_space_first():
    state = copy.deepcopy(memory().state)
    first, second = state["category_calibration"]
    first.update(margin_center=0., margin_scale=.1)
    second.update(margin_center=-2., margin_scale=.5)
    routed = DualMemory(state)
    score, _ = routed.score(query([.5]), torch.tensor([[[[.7]]]]), fusion="memory")
    # Normal distances are 0.4 and 2.5; anomaly distances are 0.5 and 3.5.
    # Apply each class's center/scale BEFORE inverse-normal-distance averaging.
    p0 = .5 + math.atan((.4 - .5) / .1) / math.pi
    p1 = .5 + math.atan((2.5 - 3.5 + 2.) / .5) / math.pi
    expected = (p0 / .4 + p1 / 2.5) / (1 / .4 + 1 / 2.5)
    assert score.item() == pytest.approx(expected, abs=2e-6)


def test_far_unknown_normal_keeps_its_head_score_instead_of_anomaly_correction():
    routed = memory()
    head = torch.tensor([[[[.1]]]])
    retrieved, _ = routed.score(query([1000.]), head, fusion="memory")
    score, confidence = routed.score(query([1000.]), head, fusion="hybrid")
    assert retrieved.item() > .5
    assert confidence.item() == 0
    assert torch.equal(score, head)


def test_upward_correction_requires_anomaly_support_but_downward_does_not():
    state = copy.deepcopy(memory(route_topk=1).state)
    # A broad normal support envelope isolates the additional anomaly evidence
    # condition; this is a controlled calibrated state, not target fitting.
    for values in state["category_calibration"]:
        values["normal_radius"] = 100.
    routed = DualMemory(state)
    low = torch.tensor([[[[.1]]]])
    near, near_conf = routed.score(query([1.05]), low, fusion="hybrid")
    far, far_conf = routed.score(query([2.]), low, fusion="hybrid")
    assert near.item() > .15 and near_conf.item() > .9
    assert far_conf.item() < 1e-10 and far.item() == pytest.approx(.1, abs=1e-7)
    high = torch.tensor([[[[.99]]]])
    down, down_conf = routed.score(query([2.]), high, fusion="hybrid")
    assert down_conf.item() > .9 and down.item() < high.item()


def test_categories_without_cross_image_evidence_are_explicitly_unsupported():
    data = cache()
    data["image_ids"] = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    routed = DualMemory.build(None, data, options(), "cpu")
    assert routed.calibration["samples"] == routed.calibration["supported_categories"] == 0
    assert all(not values["supported"] for values in routed.state["category_calibration"])
    head = torch.tensor([[[[.3, .8]]]])
    score, confidence = routed.score(query([.05, 3.05]), head, fusion="hybrid")
    pure, _ = routed.score(query([.05, 3.05]), head, fusion="memory")
    torch.testing.assert_close(score, head, rtol=0, atol=0)
    assert not confidence.any()
    assert torch.equal(pure, torch.full_like(pure, .5))


def test_missing_same_class_anomaly_bank_does_not_fall_back_to_global_anomalies():
    data = cache()
    keep = torch.arange(6)
    data = {name: values[keep] if isinstance(values, torch.Tensor) else values for name, values in data.items()}
    routed = DualMemory.build(None, data, options(route_topk=1), "cpu")
    values = next(values for values in routed.state["category_calibration"] if values["category"] == 1)
    assert not values["supported"] and values["anomaly_count"] == 0
    head = torch.tensor([[[[.8]]]])
    score, confidence = routed.score(query([3.05]), head, fusion="hybrid")
    pure, _ = routed.score(query([3.05]), head, fusion="memory")
    assert torch.equal(score, head) and not confidence.any() and pure.item() == .5


def test_independent_one_by_one_image_descriptors_reuse_the_same_retrieval_api():
    routed = memory()
    pixels = query([.05, 1.05])
    pixel_head = torch.tensor([[[[.2, .8]]]])
    image_descriptors = pixels.permute(0, 2, 3, 1).reshape(2, 2, 1, 1)
    image_head = pixel_head.reshape(2, 1, 1, 1)
    for mode in ("head", "memory", "hybrid"):
        pixel_score, pixel_conf = routed.score(pixels, pixel_head, mode)
        image_score, image_conf = routed.score(image_descriptors, image_head, mode)
        assert image_score.shape == image_conf.shape == (2, 1, 1, 1)
        torch.testing.assert_close(pixel_score.flatten(), image_score.flatten())
        torch.testing.assert_close(pixel_conf.flatten(), image_conf.flatten())
    a, _ = routed.score(pixels, pixel_head, "memory")
    b, _ = routed.score(pixels, 1 - pixel_head, "memory")
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_routed_chunking_serialization_and_target_inference_do_not_mutate_state(tmp_path):
    first = memory(query_chunk_size=1)
    snapshot = copy.deepcopy(first.state)
    state = copy.deepcopy(first.state)
    state["query_chunk_size"] = 64
    second = DualMemory(state)
    embeddings = query(torch.linspace(-1, 5, 37).tolist())
    head = torch.full((1, 1, 1, 37), .6)
    for mode in ("head", "memory", "hybrid"):
        a, ar = first.score(embeddings, head, mode)
        b, br = second.score(embeddings, head, mode)
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ar, br, atol=1e-5, rtol=1e-5)
        assert ((a >= 0) & (a <= 1)).all() and torch.isfinite(a).all()
    assert first.state["category_calibration"] == snapshot["category_calibration"]
    for name in ("normal", "anomaly", "normal_ids", "anomaly_ids", "normal_categories", "anomaly_categories"):
        torch.testing.assert_close(first.state[name], snapshot[name], rtol=0, atol=0)
    path = tmp_path / "routed.pt"
    torch.save(first.state, path)
    restored = DualMemory(torch.load(path, weights_only=True))
    expected, _ = first.score(embeddings, head)
    actual, _ = restored.score(embeddings, head)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_v2_loading_and_global_build_keep_the_old_scoring_formula_exactly():
    old = {"memory_version": 2, "train_only": True, "feature_dim": 2, "knn": 1,
           "normal": torch.tensor([[0., 0.]]), "anomaly": torch.tensor([[1., 0.]]),
           "normal_ids": torch.tensor([0]), "anomaly_ids": torch.tensor([1]),
           "calibration": {"tau_m": .3, "tau_c": .1, "samples": 2,
                           "exclude_same_image": True, "source_only": True}}
    legacy = DualMemory(old)
    embeddings, head = query([.05, .95]), torch.tensor([[[[.2, .8]]]])
    points = embeddings.permute(0, 2, 3, 1).reshape(-1, 2)
    dn = torch.cdist(points, old["normal"]).flatten()
    da = torch.cdist(points, old["anomaly"]).flatten()
    expected_memory = torch.sigmoid((dn - da) / .3).reshape_as(head)
    expected_coverage = torch.exp(-torch.minimum(dn, da) / .1).reshape_as(head)
    for mode in ("memory", "hybrid"):
        actual, coverage = legacy.score(embeddings, head, mode)
        expected = expected_memory if mode == "memory" else head + .25 * expected_coverage * (expected_memory - head)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(coverage, expected_coverage, rtol=0, atol=0)
    assert DualMemory.build(None, cache(), options(strategy="global"), "cpu").state["memory_version"] == 2


@pytest.mark.parametrize("mutate,match", [
    (lambda s: s.update(strategy="global"), "strategy"),
    (lambda s: s.update(route_topk=0), "route_topk"),
    (lambda s: s.update(query_chunk_size=0), "query_chunk_size"),
    (lambda s: s.pop("normal_categories"), "categories"),
    (lambda s: s.update(source_category_ids=[1, 0]), "category IDs"),
    (lambda s: s["category_calibration"][0].update(normal_count=0), "prototype counts"),
    (lambda s: s["category_calibration"][0].update(normal_image_count=0), "identities"),
    (lambda s: s["category_calibration"][0].update(source_quality=float("nan")), "finite"),
    (lambda s: s["category_calibration"][0].update(normal_radius=0), "positive"),
    (lambda s: s["category_calibration"][0].update(exclude_same_image=False), "source-only"),
    (lambda s: s["calibration"].update(samples=1), "sample totals"),
    (lambda s: s["calibration"].update(supported_categories=0), "support totals"),
])
def test_routed_state_rejects_broken_category_evidence_or_provenance(mutate, match):
    values = copy.deepcopy(memory().state)
    mutate(values)
    with pytest.raises(ValueError, match=match):
        DualMemory(values)
