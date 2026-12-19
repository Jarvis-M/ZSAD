"""Independent source selection, paired memories, score separation and resume."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from cvrpm import decoupled_engine as decoupled
from cvrpm import engine as legacy
from cvrpm.config import LEGACY_RECIPE, load_config
from cvrpm.data import visa_split
from cvrpm.smoke import make_fixture


class IndependentFixtureModel(nn.Module):
    """Small exact interface fixture, with demonstrably disjoint task weights."""
    architecture_version = 6

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.image_projection = nn.Linear(3, 4)
        self.image_classifier = nn.Linear(4, 1)
        self.segmentation = nn.Conv2d(3, 4, 16, stride=16)
        self.segmentation_head = nn.Conv2d(4, 1, 1)

    def forward(self, images, task=None):
        output = {}
        if task in (None, "classification"):
            embedding = F.normalize(self.image_projection(images.mean((-2, -1))), dim=-1)
            logits = self.image_classifier(embedding).squeeze(-1)
            output.update(image_logits=logits, image_embedding=embedding, image_layer_logits=logits[:, None])
        if task in (None, "segmentation"):
            features = self.segmentation(images)
            output.update(logits=self.segmentation_head(features), embedding=F.normalize(features, dim=1),
                          adapter_anchor_loss=features.sum() * 0)
        return output

    def loss(self, images, masks, labels, image_ids=None):
        output = self(images)
        cls = F.binary_cross_entropy_with_logits(output["image_logits"], labels.float())
        seg = F.binary_cross_entropy_with_logits(F.interpolate(output["logits"], masks.shape[-2:]), masks)
        return {"loss": cls + seg, "classification_loss": cls, "segmentation_loss": seg}

    def task_state_dict(self, task):
        image = task == "classification"
        return {name: value.detach().cpu().clone() for name, value in self.state_dict().items()
                if name.startswith("image_") == image}

    def load_task_state_dict(self, state, task):
        if set(state) != set(self.task_state_dict(task)):
            raise ValueError("Incompatible task state")
        self.load_state_dict({**self.state_dict(), **state}, strict=True)

    def head_state_dict(self):
        return {name: value.detach().cpu().clone() for name, value in self.state_dict().items()}

    def load_head_state_dict(self, state):
        self.load_state_dict(state, strict=True)


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False)


@pytest.fixture
def fixture_setup(tmp_path, monkeypatch):
    data = tmp_path / "data"
    make_fixture(data)
    config = load_config(LEGACY_RECIPE, overrides={
        "data_root": str(data), "output_dir": str(tmp_path / "model"), "image_size": 32,
        "device": "cpu", "cpu_threads": 2,
        "backbone": {"arch": "tiny", "weights": "", "layers": [0, 1], "adapter": {"enabled": False}},
        "model": {"hidden_dim": 16, "projection_dim": 16, "dropout": 0., "dense_refinement": False, "evidence_adaptation": False},
        "training": {"epochs": 2, "batch_size": 4, "augmentation": False, "contrastive_samples": 16},
        "memory": {"bank_size": 8, "patches_per_image": 4, "cache_per_category_per_label": 32,
                   "coreset_candidates_per_category": 32, "calibration_samples": 32},
        "evaluation": {"batch_size": 4, "pixel_bins": 512},
    })
    config["memory"]["image_bank_size"] = 4
    config["evaluation"].update(fusion="hybrid", image_memory_blend=.25, blend=.5)
    # These tests isolate the engine contract from the production DINO model.
    # Production architecture/config tests exercise their own strict identity.
    monkeypatch.setattr(decoupled, "resolve_config", copy.deepcopy)
    monkeypatch.setattr(legacy, "CVRPM", IndependentFixtureModel)
    monkeypatch.setattr(legacy, "load_checkpoint", read_checkpoint)
    monkeypatch.setattr(legacy, "model_version", lambda _value: "cvrpm_v6")
    return config


def test_task_merge_rejects_any_shared_state():
    with pytest.raises(ValueError, match="overlap"):
        decoupled._merge_tasks({"shared": torch.ones(1)}, {"shared": torch.zeros(1)})


def test_image_cache_has_one_unique_source_identity_per_image_and_balanced_cap(fixture_setup):
    config = copy.deepcopy(fixture_setup)
    config["memory"]["cache_per_category_per_label"] = 2
    source = visa_split(config["data_root"], "train")
    model = IndependentFixtureModel(config)
    cache = decoupled.extract_image_cache(model, source, config, "cpu")
    assert len(cache["embeddings"]) == len(cache["image_ids"].unique()) == 8
    assert cache["embeddings"].shape[1] == 4
    for category in cache["categories"].unique():
        for label in (0, 1):
            assert ((cache["categories"] == category) & (cache["labels"] == label)).sum() == 2
    assert all(source[index].label == label for index, label in zip(cache["image_ids"].tolist(), cache["labels"].tolist()))
    assert "TRAIN only" in cache["source"]


class RecordingAccumulator:
    calls = []

    def __init__(self, *_args):
        self.batches = []
        self.calls.append(self)

    def update(self, image_scores, _labels, maps, _masks, _valid):
        self.batches.append((image_scores.clone(), maps.clone()))

    def compute(self):
        return {}


@pytest.mark.parametrize("fusion", ["head", "memory", "hybrid"])
def test_independent_image_scores_never_use_segmentation_maps(fixture_setup, monkeypatch, fusion):
    config = fixture_setup
    source = visa_split(config["data_root"], "test")
    model = IndependentFixtureModel(config)

    class Memory:
        def __init__(self):
            self.fusions = []

        def score(self, embedding, head, fusion, blend):
            self.fusions.append(fusion)
            score = embedding[:, :1].sigmoid() if fusion == "memory" else head + blend * (embedding[:, :1].sigmoid() - head)
            return score, torch.ones_like(score)

    memories = {"pixel": Memory(), "image": Memory()}
    RecordingAccumulator.calls = []
    monkeypatch.setattr(decoupled, "MetricAccumulator", RecordingAccumulator)
    decoupled.evaluate_samples(model, memories, source, config, "cpu", "VisA", fusion=fusion)
    with torch.no_grad():
        model.segmentation.weight.add_(2)
        model.segmentation_head.bias.add_(10)
    decoupled.evaluate_samples(model, memories, source, config, "cpu", "VisA", fusion=fusion)
    before, after = RecordingAccumulator.calls
    for (old_image, _), (new_image, _) in zip(before.batches, after.batches):
        torch.testing.assert_close(old_image, new_image, rtol=0, atol=0)
    assert any(not torch.equal(a[1], b[1]) for a, b in zip(before.batches, after.batches))
    assert memories["image"].fusions == ([] if fusion == "head" else [fusion] * 4)
    assert memories["pixel"].fusions == ([] if fusion == "head" else [fusion] * 4)


def _selection_function(counter):
    original = decoupled.evaluate_samples

    def evaluate(model, memories, samples, config, device, dataset, *args, **kwargs):
        if dataset != "VisA":
            return original(model, memories, samples, config, device, dataset, *args, **kwargs)
        index = counter["epoch"]
        counter["epoch"] += 1
        # Distinct best epochs deliberately require actual snapshot composition.
        return {"dataset": dataset, "split": "test", "metrics": {"i_auroc": [.9, .8][index], "p_auroc": [.5, .95][index]}}

    return evaluate


def test_separate_best_epochs_combine_only_matching_task_weights_and_banks(fixture_setup, monkeypatch):
    config = fixture_setup
    counter = {"epoch": 0}
    monkeypatch.setattr(decoupled, "evaluate_samples", _selection_function(counter))
    best = decoupled.train_decoupled(config, skip_test=True)
    final = read_checkpoint(best)
    cls = read_checkpoint(best.parent / "best_cls.pt")
    seg = read_checkpoint(best.parent / "best_seg.pt")
    last = read_checkpoint(best.parent / "last.pt")
    assert final["selected_epochs"] == {"classification": 1, "segmentation": 2}
    assert final["selection_scores"] == {"classification": .9, "segmentation": .95}
    assert "optimizer" not in final and "epoch" not in final
    assert final["checkpoint_role"] == "combined_best"
    assert cls["task"] == "classification" and seg["task"] == "segmentation"
    for snapshot in (cls, seg):
        for name, value in snapshot["heads"].items():
            torch.testing.assert_close(final["heads"][name], value, rtol=0, atol=0)
    assert set(cls["heads"]).isdisjoint(seg["heads"])
    for name in ("normal", "anomaly", "normal_ids", "anomaly_ids"):
        torch.testing.assert_close(final["memory"]["image"][name], cls["memory"][name], rtol=0, atol=0)
        torch.testing.assert_close(final["memory"]["pixel"][name], seg["memory"][name], rtol=0, atol=0)
    assert last["checkpoint_role"] == "last" and last["epoch"] == 1
    assert last["best_cls_snapshot"]["selected_epoch"] == 1
    assert last["best_seg_snapshot"]["selected_epoch"] == 2
    for path in (best, best.parent / "best_cls.pt", best.parent / "best_seg.pt"):
        with pytest.raises(ValueError, match="only last.pt"):
            decoupled.train_decoupled(config, resume=path, skip_test=True)


def test_combined_reload_matches_and_branch_or_last_cannot_evaluate(fixture_setup, monkeypatch, tmp_path):
    config = fixture_setup
    best = decoupled.train_decoupled(config)
    expected = json.loads((best.parent / "metrics.json").read_text())
    result = decoupled.evaluate_decoupled_checkpoint(read_checkpoint(best), best, {"output_dir": str(tmp_path / "reloaded")})
    assert result == expected
    for name in ("best_cls.pt", "best_seg.pt", "last.pt"):
        with pytest.raises(ValueError, match="combined_best"):
            decoupled.evaluate_decoupled_checkpoint(read_checkpoint(best.parent / name), best.parent / name)


def test_last_resume_reproduces_full_training_and_selected_memories(fixture_setup, monkeypatch, tmp_path):
    config = fixture_setup
    completed = decoupled.train_decoupled(config, skip_test=True)
    expected = read_checkpoint(completed)
    interrupted_config = copy.deepcopy(config)
    interrupted_config["output_dir"] = str(tmp_path / "interrupted")
    original_save = legacy.atomic_save

    class Interrupted(Exception):
        pass

    def save_then_interrupt(path, state):
        original_save(path, state)
        if Path(path).name == "last.pt" and state["epoch"] == 0:
            raise Interrupted("after committed first epoch")

    with monkeypatch.context() as context:
        context.setattr(legacy, "atomic_save", save_then_interrupt)
        with pytest.raises(Interrupted):
            decoupled.train_decoupled(interrupted_config, skip_test=True)
    resumed_config = copy.deepcopy(config)
    resumed_config["output_dir"] = str(tmp_path / "resumed")
    resumed = decoupled.train_decoupled(resumed_config, Path(interrupted_config["output_dir"]) / "last.pt", skip_test=True)
    actual = read_checkpoint(resumed)
    assert actual["selected_epochs"] == expected["selected_epochs"]
    assert actual["selection_scores"] == expected["selection_scores"]
    for name, value in expected["heads"].items():
        torch.testing.assert_close(actual["heads"][name], value, rtol=0, atol=0)
    for task in ("image", "pixel"):
        for name in ("normal", "anomaly", "normal_ids", "anomaly_ids"):
            torch.testing.assert_close(actual["memory"][task][name], expected["memory"][task][name], rtol=0, atol=0)


def real_tiny_config(tmp_path):
    data = tmp_path / "real_interface_data"
    make_fixture(data)
    return load_config(LEGACY_RECIPE, overrides={
        "data_root": str(data), "output_dir": str(tmp_path / "real_interface_model"), "image_size": 32,
        "device": "cpu", "cpu_threads": 2,
        "backbone": {"arch": "tiny", "weights": "", "layers": [0, 1],
                     "adapter": {"enabled": True, "bottleneck_dim": 4}},
        "model": {"hidden_dim": 16, "projection_dim": 16, "dropout": 0., "context_dilations": [1, 2],
                  "task_decoupling": True, "dense_refinement": False, "evidence_adaptation": False, "image_adapter_dim": 4},
        "training": {"epochs": 2, "batch_size": 4, "augmentation": False, "contrastive_samples": 16},
        "memory": {"bank_size": 8, "image_bank_size": 4, "patches_per_image": 4, "cache_per_category_per_label": 32,
                   "coreset_candidates_per_category": 32, "calibration_samples": 32, "query_chunk_size": 8},
        "evaluation": {"batch_size": 4, "pixel_bins": 512, "fusion": "hybrid", "ablations": True},
    })


def test_real_v6_tiny_training_dispatch_bundle_reload_and_ablations(tmp_path):
    config = real_tiny_config(tmp_path)
    with pytest.warns(UserWarning, match="random test"):
        path = legacy.train(config)
    checkpoint = legacy.load_checkpoint(path)
    assert checkpoint["checkpoint_role"] == "combined_best"
    assert checkpoint["model_version"] == "cvrpm_v6"
    assert set(checkpoint["selected_epochs"]) == {"classification", "segmentation"}
    assert len(checkpoint["history"]) == 2
    assert all(row["classification_gradient_norm"] > 0 and row["segmentation_gradient_norm"] > 0 for row in checkpoint["history"])
    assert set(checkpoint["memory"]) == {"pixel", "image"}
    assert all(checkpoint["memory"][task]["train_only"] for task in ("pixel", "image"))
    expected = json.loads((path.parent / "metrics.json").read_text())
    assert expected["VisA"]["metrics"]["i_auroc"] == pytest.approx(checkpoint["selection_scores"]["classification"], abs=1e-12)
    assert expected["VisA"]["metrics"]["p_auroc"] == pytest.approx(checkpoint["selection_scores"]["segmentation"], abs=1e-12)
    with pytest.warns(UserWarning, match="random test"):
        actual = legacy.evaluate_checkpoint(path, {"output_dir": str(tmp_path / "real_reloaded")})
    assert actual == expected
    assert set(actual) == {"VisA", "MockTarget"}
    assert all(result["image_fusion"] == "independent_image_hybrid" for result in actual.values())
    assert (path.parent / "metrics_head.csv").is_file()
    assert (path.parent / "metrics_memory.csv").is_file()
    memory_results = json.loads((path.parent / "metrics_memory.json").read_text())
    assert all(row["image_fusion"] == "independent_image_memory" for row in memory_results.values())
    provenance = json.loads((tmp_path / "real_reloaded" / "evaluation_provenance.json").read_text())
    assert provenance["selected_epochs"] == checkpoint["selected_epochs"]
    assert provenance["image_score_uses_segmentation_map"] is False
    with pytest.raises(ValueError, match="only last.pt"):
        legacy.train(config, resume=path, skip_test=True)


def test_real_v6_last_resume_keeps_source_selected_task_pair(tmp_path):
    config = real_tiny_config(tmp_path)
    config["evaluation"]["ablations"] = False
    with pytest.warns(UserWarning, match="random test"):
        path = legacy.train(config, skip_test=True)
    before = legacy.load_checkpoint(path)
    resumed_config = copy.deepcopy(config)
    resumed_config["output_dir"] = str(tmp_path / "real_resume")
    with pytest.warns(UserWarning, match="random test"):
        resumed_path = legacy.train(resumed_config, resume=path.parent / "last.pt", skip_test=True)
    after = legacy.load_checkpoint(resumed_path)
    assert after["selected_epochs"] == before["selected_epochs"]
    assert after["selection_scores"] == before["selection_scores"]
    for name, value in before["heads"].items():
        torch.testing.assert_close(after["heads"][name], value, rtol=0, atol=0)


def test_real_v6_different_epoch_composition_preserves_each_native_task_score(tmp_path, monkeypatch):
    config = real_tiny_config(tmp_path)
    config["evaluation"]["ablations"] = False
    original_evaluate = decoupled.evaluate_samples
    native_metrics = []

    def force_different_best_epochs(*args, **kwargs):
        result = original_evaluate(*args, **kwargs)
        native_metrics.append(copy.deepcopy(result["metrics"]))
        # Force a composition even if this tiny fixture has tied AUROCs.
        # Native metrics are retained to verify the combined model afterward.
        result["metrics"]["i_auroc"] = [.9, .8][len(native_metrics) - 1]
        result["metrics"]["p_auroc"] = [.5, .95][len(native_metrics) - 1]
        return result

    with monkeypatch.context() as context:
        context.setattr(decoupled, "evaluate_samples", force_different_best_epochs)
        with pytest.warns(UserWarning, match="random test"):
            path = legacy.train(config, skip_test=True)
    checkpoint = legacy.load_checkpoint(path)
    assert checkpoint["selected_epochs"] == {"classification": 1, "segmentation": 2}
    with pytest.warns(UserWarning, match="random test"):
        model = legacy.CVRPM(config).eval()
    model.load_head_state_dict(checkpoint["heads"])
    memory = decoupled._memory_bundle(checkpoint["memory"], "cpu")
    result = original_evaluate(model, memory, visa_split(config["data_root"], "test"), config, "cpu", "VisA")
    assert result["metrics"]["i_auroc"] == pytest.approx(native_metrics[0]["i_auroc"], abs=1e-12)
    assert result["metrics"]["p_auroc"] == pytest.approx(native_metrics[1]["p_auroc"], abs=1e-12)
