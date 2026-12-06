"""Source-only feature calibration and conservative anomaly-score fusion."""
from __future__ import annotations

import copy

import pytest
import torch

from cvrpm.memory import DualMemory, balanced_coreset, knn_distance


def options(**overrides):
    result = {"bank_size": 2, "knn": 1, "coreset_candidates_per_category": 16, "calibration_samples": 4}
    result.update(overrides)
    return result


def cache():
    return {"embeddings": torch.tensor([[0., 0.], [.2, 0.], [1., 0.], [1.2, 0.]]),
            "labels": torch.tensor([0, 0, 1, 1]), "image_ids": torch.arange(4),
            "categories": torch.zeros(4, dtype=torch.long), "source": "VisA 2cls_highshot TRAIN only"}


def state():
    return {"memory_version": 2, "train_only": True, "feature_dim": 2, "knn": 1,
            "normal": torch.tensor([[0., 0.]]), "anomaly": torch.tensor([[1., 0.]]),
            "normal_ids": torch.tensor([0]), "anomaly_ids": torch.tensor([1]),
            "calibration": {"tau_m": .3, "tau_c": .1, "samples": 2,
                            "exclude_same_image": True, "source_only": True}}


def test_knn_excludes_every_same_image_key_and_keeps_finite_gradients():
    queries = torch.tensor([[0.], [5.], [10.]], requires_grad=True)
    result = knn_distance(queries, torch.tensor([[0.], [.1], [5.]]), k=3,
                          query_ids=torch.tensor([8, 9, 8]), prototype_ids=torch.tensor([8, 8, 9]), chunk_size=2)
    torch.testing.assert_close(result, torch.tensor([5., 4.95, 5.]))
    result.mean().backward()
    assert torch.isfinite(queries.grad).all() and queries.grad.abs().sum() > 0


def test_self_only_query_is_explicit_and_does_not_poison_other_gradients():
    queries = torch.tensor([[0.], [2.]], requires_grad=True)
    result = knn_distance(queries, torch.tensor([[0.], [1.]]), query_ids=torch.tensor([1, 2]),
                          prototype_ids=torch.tensor([1, 1]))
    assert torch.isinf(result[0]) and torch.isfinite(result[1])
    result[torch.isfinite(result)].mean().backward()
    assert torch.isfinite(queries.grad).all() and queries.grad[0] == 0


def test_coreset_fills_budget_when_last_category_is_scarce_and_is_reproducible():
    features = torch.arange(202, dtype=torch.float32).reshape(101, 2)
    categories = torch.tensor([0] * 100 + [1])
    before = torch.get_rng_state().clone()
    a = balanced_coreset(features, categories, 10, 32, torch.Generator().manual_seed(7))
    b = balanced_coreset(features, categories, 10, 32, torch.Generator().manual_seed(7))
    assert len(a) == len(a.unique()) == 10
    assert (categories[a] == 0).sum() == 9 and (categories[a] == 1).sum() == 1
    assert torch.equal(a, b) and torch.equal(before, torch.get_rng_state())


def test_coreset_balances_populated_categories_and_rejects_impossible_budget():
    features = torch.randn(30, 4)
    categories = torch.arange(3).repeat_interleave(10)
    selected = balanced_coreset(features, categories, 9, 8, torch.Generator().manual_seed(9))
    assert torch.equal(torch.bincount(categories[selected]), torch.tensor([3, 3, 3]))
    with pytest.raises(ValueError, match="number of source categories"):
        balanced_coreset(features, categories, 2, 8, torch.Generator())


def test_source_calibration_excludes_self_matches_and_never_calls_model():
    class UnusableModel:
        def project(self, *_args):
            raise AssertionError("Features must not be reprojected")

    memory = DualMemory.build(UnusableModel(), cache(), options(), "cpu")
    # Every nearest same-class cross-image neighbor is exactly 0.2 away.
    # Including self-matches would give zero and collapse this coverage scale.
    assert memory.calibration["tau_c"] == pytest.approx(.2, abs=1e-6)
    assert memory.calibration["tau_m"] == pytest.approx(.6, abs=1e-6)
    assert memory.calibration["samples"] == 4
    assert memory.state["source"] == "VisA 2cls_highshot TRAIN only"
    assert memory.state["memory_version"] == 2 and memory.state["train_only"]


def test_build_preserves_category_balance_and_source_image_identity():
    data = cache()
    data = {key: value.repeat(3, 1) if key == "embeddings" else value.repeat(3)
            for key, value in data.items() if isinstance(value, torch.Tensor)}
    data["image_ids"] = torch.arange(12)
    data["categories"] = torch.arange(3).repeat_interleave(4)
    memory = DualMemory.build(None, data, options(bank_size=6, calibration_samples=12), "cpu")
    for name in ("normal", "anomaly"):
        assert memory.state[name].shape == (6, 2)
        assert torch.equal(torch.bincount(memory.state[name + "_categories"]), torch.tensor([2, 2, 2]))
        assert set(memory.state[name + "_ids"].tolist()) <= set(data["image_ids"].tolist())


def test_build_requires_both_classes_and_cross_image_calibration():
    data = cache()
    data["labels"].zero_()
    with pytest.raises(ValueError, match="anomaly patches"):
        DualMemory.build(None, data, options(), "cpu")
    data = {"embeddings": torch.tensor([[0., 0.], [1., 0.]]), "labels": torch.tensor([0, 1]),
            "image_ids": torch.tensor([8, 9]), "categories": torch.tensor([0, 0])}
    with pytest.raises(ValueError, match="cross-image"):
        DualMemory.build(None, data, options(), "cpu")


def test_smooth_memory_correction_preserves_uncovered_head_predictions():
    memory = DualMemory(state())
    embeddings = torch.tensor([[[[100., .95]], [[100., 0.]]]])
    head = torch.tensor([[[[.8, .2]]]])
    fused, coverage = memory.score(embeddings, head, fusion="hybrid", blend=.25)
    assert coverage[0, 0, 0, 0] == 0 and fused[0, 0, 0, 0] == head[0, 0, 0, 0]
    assert coverage[0, 0, 0, 1] > .5
    assert head[0, 0, 0, 1] < fused[0, 0, 0, 1] <= .45
    pure, _ = memory.score(embeddings, head, fusion="memory")
    torch.testing.assert_close(fused, head + .25 * coverage * (pure - head))


def test_all_fusions_are_bounded_immutable_and_serialize_identically(tmp_path):
    input_state = state()
    memory = DualMemory(input_state)
    snapshot = copy.deepcopy(memory.state)
    input_state["normal"].add_(10)
    embeddings = torch.tensor([[[[.05, .95]], [[0., 0.]]]], requires_grad=True)
    head = torch.tensor([[[[.2, .8]]]], requires_grad=True)
    for mode in ("head", "memory", "hybrid"):
        score, coverage = memory.score(embeddings, head, fusion=mode)
        assert score.shape == coverage.shape == (1, 1, 1, 2)
        assert torch.isfinite(score).all() and ((score >= 0) & (score <= 1)).all()
        assert not score.requires_grad
        if mode == "head":
            torch.testing.assert_close(score, head)
            assert not coverage.any()
    for key in ("normal", "anomaly", "normal_ids", "anomaly_ids"):
        torch.testing.assert_close(memory.state[key], snapshot[key])
    assert memory.calibration == snapshot["calibration"]
    path = tmp_path / "memory.pt"
    torch.save(memory.state, path)
    restored = DualMemory(torch.load(path, weights_only=True))
    a, ar = memory.score(embeddings, head)
    b, br = restored.score(embeddings, head)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(ar, br)


@pytest.mark.parametrize("mutation,match", [
    (lambda s: s.pop("memory_version"), "legacy"),
    (lambda s: s.update(train_only=False), "source-training"),
    (lambda s: s.update(feature_dim=3), "dimension"),
    (lambda s: s["calibration"].update(tau_m=0), "finite and positive"),
    (lambda s: s["calibration"].update(exclude_same_image=False), "exclude same-image"),
])
def test_rejects_incompatible_or_untrusted_memory(mutation, match):
    values = state()
    mutation(values)
    with pytest.raises(ValueError, match=match):
        DualMemory(values)


def test_score_rejects_bad_shapes_probabilities_and_modes():
    memory = DualMemory(state())
    embeddings, scores = torch.zeros(1, 2, 2, 2), torch.full((1, 1, 2, 2), .5)
    with pytest.raises(ValueError, match="shape"):
        memory.score(torch.zeros(1, 3, 2, 2), scores)
    with pytest.raises(ValueError, match=r"\[0,1\]"):
        memory.score(embeddings, scores + 1)
    with pytest.raises(ValueError, match="Unknown fusion"):
        memory.score(embeddings, scores, fusion="gated")
    with pytest.raises(ValueError, match="blend"):
        memory.score(embeddings, scores, blend=-1)
