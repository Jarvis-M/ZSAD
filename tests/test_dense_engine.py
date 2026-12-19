"""Dense-only crop training, independent classification, v7 selection and resume."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from cvrpm import decoupled_engine as decoupled
from cvrpm import engine as legacy
from cvrpm.config import LEGACY_RECIPE, load_config
from cvrpm.data import visa_split
from cvrpm.smoke import make_fixture


def dense_config(tmp_path):
    data = tmp_path / "data"
    make_fixture(data)
    return load_config(LEGACY_RECIPE, overrides={
        "data_root": str(data), "output_dir": str(tmp_path / "model"), "image_size": 32,
        "device": "cpu", "cpu_threads": 2,
        "backbone": {"arch": "tiny", "weights": "", "layers": [0, 1],
                     "adapter": {"enabled": True, "bottleneck_dim": 4}},
        "model": {"hidden_dim": 16, "projection_dim": 16, "dropout": .2, "context_dilations": [1, 2],
                  "task_decoupling": True, "dense_refinement": True, "evidence_adaptation": False, "image_adapter_dim": 4, "detail_width": 8},
        "training": {"epochs": 2, "batch_size": 4, "augmentation": True, "contrastive_samples": 16},
        "memory": {"bank_size": 8, "image_bank_size": 4, "patches_per_image": 4, "cache_per_category_per_label": 32,
                   "coreset_candidates_per_category": 32, "calibration_samples": 32, "query_chunk_size": 8, "crop_views": 1},
        "evaluation": {"batch_size": 4, "pixel_bins": 512, "fusion": "hybrid", "tile_inference": False},
    })


def test_dense_selection_balances_region_recovery_and_legacy_stays_auroc():
    first = {"p_auroc": .99, "p_pro": .2}
    second = {"p_auroc": .95, "p_pro": .9}
    v6, v7 = SimpleNamespace(architecture_version=6), SimpleNamespace(architecture_version=7)
    assert decoupled._segmentation_selection(first, v6)[0] > decoupled._segmentation_selection(second, v6)[0]
    assert decoupled._segmentation_selection(first, v7)[0] < decoupled._segmentation_selection(second, v7)[0]
    score, name, components = decoupled._segmentation_selection(second, v7)
    assert score == pytest.approx(.925)
    assert name == "mean(p_auroc,p_pro)" and components == second
    with pytest.raises(ValueError, match="p_pro"):
        decoupled._segmentation_selection({"p_auroc": .99}, v7)


def test_crop_loss_keeps_global_rng_and_class_gradient_unchanged():
    class CropModel(nn.Module):
        architecture_version = 7

        def __init__(self):
            super().__init__()
            self.classification = nn.Parameter(torch.tensor(2.))
            self.segmentation = nn.Parameter(torch.tensor(3.))
            self.calls = 0

        def segmentation_loss(self, images, masks, image_ids=None):
            self.calls += 1
            # Emulate crop dropout and contrastive sampling consuming global RNG.
            discarded = torch.rand(11)
            value = self.segmentation.square() + discarded.sum() * 0
            return {"loss": value, "segmentation_loss": value}

    model = CropModel()
    config = {"seed": 42, "model": {"task_decoupling": True, "dense_refinement": True},
              "training": {"loss_crop": .5, "crop_ratio": .625, "amp": False}}
    images, masks = torch.ones(2, 3, 32, 32), torch.zeros(2, 1, 32, 32)
    losses = {"loss": model.classification.square() + model.segmentation.square(),
              "classification_loss": model.classification.square(), "segmentation_loss": model.segmentation.square()}
    before = torch.get_rng_state().clone()
    augmented = decoupled._add_crop_loss(model, losses, images, masks, torch.arange(2), config, "cpu", decoupled._crop_generator(config, 0))
    assert torch.equal(before, torch.get_rng_state())
    assert model.calls == 1 and augmented["crop_loss"].item() == 9
    augmented["loss"].backward()
    assert model.classification.grad.item() == 4
    assert model.segmentation.grad.item() == 9


def test_crop_generator_is_epoch_deterministic_without_global_rng():
    config = {"seed": 19}
    before = torch.get_rng_state().clone()
    first = torch.randint(1000, (20,), generator=decoupled._crop_generator(config, 3))
    replay = torch.randint(1000, (20,), generator=decoupled._crop_generator(config, 3))
    next_epoch = torch.randint(1000, (20,), generator=decoupled._crop_generator(config, 4))
    assert torch.equal(first, replay) and not torch.equal(first, next_epoch)
    assert torch.equal(before, torch.get_rng_state())


def test_v6_checkpoint_cannot_resume_dense_v7():
    checkpoint = {"format_version": 2, "model_version": "cvrpm_v6", "checkpoint_role": "last", "stage": "joint"}
    config = {"model": {"task_decoupling": True, "dense_refinement": True}}
    with pytest.raises(ValueError, match="version differs"):
        decoupled._validate_resume(checkpoint, config, None, None)


def test_resume_cannot_mix_global_and_tiled_source_selection(tmp_path):
    config = dense_config(tmp_path)
    checkpoint = {"format_version": 2, "model_version": "cvrpm_v7", "checkpoint_role": "last", "stage": "joint",
                  "selection_protocol": legacy.EVALUATION_PROTOCOL, "config": copy.deepcopy(config)}
    config["evaluation"]["tile_inference"] = True
    with pytest.raises(ValueError, match="tile_inference"):
        decoupled._validate_resume(checkpoint, config, None, None)


def test_actual_v6_v7_two_training_steps_preserve_classification_updates(tmp_path):
    config = dense_config(tmp_path)
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(81)
    images = torch.randn(4, 3, 32, 32, generator=generator)
    masks = torch.zeros(4, 1, 32, 32)
    masks[2:, :, :16, :16] = 1
    labels, ids = torch.tensor([0, 0, 1, 1]), torch.arange(4)
    states = []
    for dense in (False, True):
        branch_config = copy.deepcopy(config)
        branch_config["model"]["dense_refinement"] = dense
        torch.manual_seed(42)
        with pytest.warns(UserWarning, match="random test"):
            model = legacy.CVRPM(branch_config).train()
        optimizer = legacy.build_optimizer(model, branch_config["training"])
        class_parameters = [p for name, p in model.named_parameters() if p.requires_grad and model._classification_key(name)]
        seg_parameters = [p for name, p in model.named_parameters() if p.requires_grad and not model._classification_key(name)]
        crop_generator = decoupled._crop_generator(branch_config, 0)
        for _ in range(2):
            augmented_images, augmented_masks = legacy.augment_pair(images, masks)
            optimizer.zero_grad(set_to_none=True)
            losses = model.loss(augmented_images, augmented_masks, labels, image_ids=ids)
            losses = decoupled._add_crop_loss(model, losses, augmented_images, augmented_masks, ids,
                                             branch_config, "cpu", crop_generator)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(class_parameters, branch_config["training"]["grad_clip"], error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(seg_parameters, branch_config["training"]["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
        states.append(model.task_state_dict("classification"))
    assert set(states[0]) == set(states[1])
    for name in states[0]:
        torch.testing.assert_close(states[0][name], states[1][name], rtol=0, atol=0)


def test_actual_dense_train_checkpoint_selection_reload_and_completed_resume(tmp_path):
    config = dense_config(tmp_path)
    with pytest.warns(UserWarning, match="random test"):
        path = legacy.train(config)
    checkpoint = legacy.load_checkpoint(path)
    assert checkpoint["model_version"] == "cvrpm_v7"
    assert checkpoint["selection_metrics"]["segmentation"] == "mean(p_auroc,p_pro)"
    components = checkpoint["selection_components"]["segmentation"]
    assert checkpoint["selection_scores"]["segmentation"] == pytest.approx((components["p_auroc"] + components["p_pro"]) / 2)
    assert all(row["crop_loss"] > 0 for row in checkpoint["history"])
    assert all(row["segmentation_selection_metric"] == "mean(p_auroc,p_pro)" for row in checkpoint["history"])
    assert checkpoint["tile_protocol"]["tile_inference"] is False
    assert checkpoint["crop_supervision"]["classification_uses_crops"] is False
    expected = json.loads((path.parent / "metrics.json").read_text())
    assert (expected["VisA"]["metrics"]["p_auroc"] + expected["VisA"]["metrics"]["p_pro"]) / 2 == pytest.approx(checkpoint["selection_scores"]["segmentation"])
    with pytest.warns(UserWarning, match="random test"):
        actual = legacy.evaluate_checkpoint(path, {"output_dir": str(tmp_path / "reloaded")})
    assert actual == expected
    resumed_config = copy.deepcopy(config)
    resumed_config["output_dir"] = str(tmp_path / "resumed")
    with pytest.warns(UserWarning, match="random test"):
        resumed_path = legacy.train(resumed_config, path.parent / "last.pt", skip_test=True)
    resumed = legacy.load_checkpoint(resumed_path)
    assert resumed["selected_epochs"] == checkpoint["selected_epochs"]
    for name, value in checkpoint["heads"].items():
        torch.testing.assert_close(resumed["heads"][name], value, rtol=0, atol=0)
    with pytest.raises(ValueError, match="only last.pt"):
        legacy.train(config, path, skip_test=True)


def test_dense_epoch_boundary_crop_resume_is_exact(tmp_path, monkeypatch):
    config = dense_config(tmp_path)
    with pytest.warns(UserWarning, match="random test"):
        full_path = legacy.train(config, skip_test=True)
    full = legacy.load_checkpoint(full_path)
    interrupted_config = copy.deepcopy(config)
    interrupted_config["output_dir"] = str(tmp_path / "interrupted")
    save = legacy.atomic_save

    class Interrupted(Exception):
        pass

    def save_and_stop(path, state):
        save(path, state)
        if Path(path).name == "last.pt" and state["epoch"] == 0:
            raise Interrupted()

    with monkeypatch.context() as context:
        context.setattr(legacy, "atomic_save", save_and_stop)
        with pytest.warns(UserWarning, match="random test"), pytest.raises(Interrupted):
            legacy.train(interrupted_config, skip_test=True)
    resumed_config = copy.deepcopy(config)
    resumed_config["output_dir"] = str(tmp_path / "exact_resume")
    last_path = Path(interrupted_config["output_dir"]) / "last.pt"
    assert "1000003" in legacy.load_checkpoint(last_path)["crop_sampling"]["epoch_seed_formula"]
    with pytest.warns(UserWarning, match="random test"):
        resumed_path = legacy.train(resumed_config, last_path, skip_test=True)
    resumed = legacy.load_checkpoint(resumed_path)
    assert resumed["selected_epochs"] == full["selected_epochs"]
    assert resumed["selection_scores"] == full["selection_scores"]
    assert [row["crop_loss"] for row in resumed["history"]] == [row["crop_loss"] for row in full["history"]]
    for name, value in full["heads"].items():
        torch.testing.assert_close(resumed["heads"][name], value, rtol=0, atol=0)


def test_dense_tiling_does_not_change_global_classification_scores(tmp_path, monkeypatch):
    config = dense_config(tmp_path)
    source = visa_split(config["data_root"], "test")
    with pytest.warns(UserWarning, match="random test"):
        model = legacy.CVRPM(config).eval()
    calls, accumulators = [], []
    original = model.forward

    def record(images, task=None):
        calls.append(task)
        return original(images, task)

    class Accumulator:
        def __init__(self, *_args):
            self.images = []
            accumulators.append(self)

        def update(self, image_scores, *_args):
            self.images.append(image_scores.clone())

        def compute(self):
            return {}

    monkeypatch.setattr(model, "forward", record)
    monkeypatch.setattr(decoupled, "MetricAccumulator", Accumulator)
    decoupled.evaluate_samples(model, None, source, config, "cpu", "VisA", fusion="head")
    assert calls == [None, None]
    calls.clear()
    config["evaluation"]["tile_inference"] = True
    result = decoupled.evaluate_samples(model, None, source, config, "cpu", "VisA", fusion="head")
    assert calls.count(None) == 2 and calls.count("segmentation") > 0
    assert result["tile_protocol"]["tile_inference"] is True
    for plain, tiled in zip(accumulators[0].images, accumulators[1].images):
        torch.testing.assert_close(plain, tiled, rtol=0, atol=0)
