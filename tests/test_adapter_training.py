"""Token-adapter optimization, checkpoint identity and matching-memory resume."""
from __future__ import annotations

import copy
import json

import pytest
import torch

import cvrpm.engine as engine
from cvrpm.config import LEGACY_RECIPE, load_config, resolve_config
from cvrpm.data import visa_split
from cvrpm.memory import DualMemory
from cvrpm.model import CVRPM
from cvrpm.smoke import make_fixture


def adapter_config(tmp_path, *, enabled=True, epochs=2):
    data = tmp_path / "data"
    make_fixture(data)
    adapter = {"enabled": enabled}
    if enabled:
        adapter.update(bottleneck_dim=8, layers=[0, 1], scale=.1, dropout=0., gradient_checkpointing=True)
    config = load_config(LEGACY_RECIPE, overrides={
        "data_root": str(data), "output_dir": str(tmp_path / "model"), "image_size": 32,
        "device": "cpu", "cpu_threads": 2,
        "backbone": {"arch": "tiny", "weights": "", "layers": [0, 1], "adapter": adapter},
        "model": {"hidden_dim": 16, "projection_dim": 16, "dropout": 0., "context_dilations": [1, 2], "task_decoupling": False, "dense_refinement": False, "evidence_adaptation": False},
        "training": {"epochs": epochs, "batch_size": 4, "contrastive_samples": 16,
                     "learning_rate": .002, "min_lr": .00002, "augmentation": False},
        "memory": {"strategy": "global", "bank_size": 8, "patches_per_image": 4, "cache_per_category_per_label": 32,
                   "coreset_candidates_per_category": 32, "calibration_samples": 32},
        "evaluation": {"pixel_bins": 512, "batch_size": 4, "fusion": "memory", "blend": .25},
    })
    torch.set_num_threads(config["cpu_threads"])
    return config


def make_model(config):
    with pytest.warns(UserWarning, match="random test"):
        return CVRPM(config)


def adapter_weights(state):
    return {name: tensor for name, tensor in state.items() if name.startswith("encoder.task_adapters.")}


def assert_tensors_equal(expected, actual):
    assert expected.keys() == actual.keys()
    for name in expected:
        torch.testing.assert_close(expected[name], actual[name], rtol=0, atol=0)


def test_optimizer_has_separate_adapter_lr_and_both_cosines_reach_minimum(tmp_path):
    config = adapter_config(tmp_path, epochs=20)
    model = make_model(config)
    optimizer = engine.build_optimizer(model, config["training"])
    assert [group["group_name"] for group in optimizer.param_groups] == ["task_heads", "backbone_adapters"]
    expected_adapters = {id(parameter) for name, parameter in model.named_parameters()
                         if parameter.requires_grad and name.startswith("encoder.task_adapters.")}
    actual_adapters = {id(parameter) for parameter in optimizer.param_groups[1]["params"]}
    assert expected_adapters and expected_adapters == actual_adapters
    heads = {id(parameter) for parameter in optimizer.param_groups[0]["params"]}
    assert not heads & actual_adapters
    assert heads | actual_adapters == {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    first = engine.set_epoch_learning_rates(optimizer, config["training"], 0)
    last = engine.set_epoch_learning_rates(optimizer, config["training"], 19)
    assert first["task_heads"] == pytest.approx(.002)
    assert first["backbone_adapters"] == pytest.approx(.00002)
    assert last["task_heads"] == pytest.approx(.00002)
    assert last["backbone_adapters"] == pytest.approx(.0000002)


def test_two_real_optimizer_steps_update_adapters_and_keep_original_encoder_frozen(tmp_path):
    torch.manual_seed(7)
    config = adapter_config(tmp_path)
    model = make_model(config).train()
    optimizer = engine.build_optimizer(model, config["training"])
    before_adapter = adapter_weights(model.head_state_dict())
    before_base = {name: parameter.detach().clone() for name, parameter in model.encoder.named_parameters()
                   if not name.startswith("task_adapters.")}
    images = torch.randn(4, 3, 32, 32)
    masks = torch.zeros(4, 1, 32, 32)
    masks[2:, :, :16, :16] = 1
    labels = torch.tensor([0, 0, 1, 1])
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        losses = model.loss(images, masks, labels, image_ids=torch.arange(4))
        assert "adapter_anchor_loss" in losses
        assert all(torch.isfinite(value) for value in losses.values())
        losses["loss"].backward()
        for name, parameter in model.encoder.named_parameters():
            if name.startswith("task_adapters."):
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
            else:
                assert not parameter.requires_grad and parameter.grad is None, name
        optimizer.step()
    after = adapter_weights(model.head_state_dict())
    assert any(not torch.equal(value, after[name]) for name, value in before_adapter.items())
    for name, parameter in model.encoder.named_parameters():
        if name in before_base:
            torch.testing.assert_close(parameter, before_base[name], rtol=0, atol=0)
    assert model.architecture_version == 5


def test_optimizer_rejects_accidentally_trainable_original_dino_weights(tmp_path):
    config = adapter_config(tmp_path)
    model = make_model(config)
    parameter = next(parameter for name, parameter in model.encoder.named_parameters()
                     if not name.startswith("task_adapters."))
    parameter.requires_grad_(True)
    with pytest.raises(ValueError, match="base weights must remain frozen"):
        engine.build_optimizer(model, config["training"])


@pytest.fixture
def selected_adapter_run(tmp_path, monkeypatch):
    """Control validation rankings while exercising real training and bank builds."""
    config = adapter_config(tmp_path)
    built, validated = [], []
    original_build = engine.DualMemory.build
    original_evaluate = engine.evaluate_samples

    def build(cls, model, cache, options, device, seed=42):
        memory = original_build(model, cache, options, device, seed)
        built.append({name: value.clone() for name, value in model.head_state_dict().items()})
        memory.state["adapter_test_epoch"] = len(built)
        return memory

    def evaluate(model, memory, samples, options, device, dataset, save_dir=None, fusion=None):
        result = original_evaluate(model, memory, samples, options, device, dataset, save_dir, fusion)
        value = [.9, .2][len(validated)]
        result["metrics"]["i_auroc"] = value
        result["metrics"]["p_auroc"] = value
        validated.append(value)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(engine.DualMemory, "build", classmethod(build))
        patch.setattr(engine, "evaluate_samples", evaluate)
        with pytest.warns(UserWarning, match="random test"):
            path = engine.train(config, skip_test=True)
    assert len(built) == len(validated) == 2
    return config, path, built


def test_best_and_last_preserve_actual_adapter_weights_and_matching_memories(selected_adapter_run):
    config, path, built = selected_adapter_run
    best = engine.load_checkpoint(path)
    last = engine.load_checkpoint(path.parent / "last.pt")
    assert best["model_version"] == last["model_version"] == "cvrpm_v5"
    assert best["selected_epoch"] == best["memory_epoch"] == best["memory"]["adapter_test_epoch"] == 1
    assert last["epoch"] == 1 and last["best_snapshot"]["memory"]["adapter_test_epoch"] == 1
    assert_tensors_equal(built[0], best["heads"])
    assert_tensors_equal(built[1], last["heads"])
    assert adapter_weights(best["heads"])
    assert any(not torch.equal(built[0][name], built[1][name]) for name in adapter_weights(built[0]))
    assert all(not name.startswith("encoder.") or name.startswith("encoder.task_adapters.") for name in best["heads"])
    assert len(best["optimizer"]["param_groups"]) == len(last["optimizer"]["param_groups"]) == 2
    assert {group["name"] for group in best["scheduler"]["groups"]} == {"task_heads", "backbone_adapters"}
    summary = json.loads((path.parent / "training_summary.json").read_text())
    assert summary["model_version"] == "cvrpm_v5" and summary["base_encoder_frozen"]
    assert summary["trainable_token_adapter_parameters"] > 0


def test_saved_adapter_and_memory_reload_reproduce_inference(selected_adapter_run, tmp_path):
    config, path, _built = selected_adapter_run
    best = engine.load_checkpoint(path)
    model = make_model(config).eval()
    model.load_head_state_dict(best["heads"])
    memory = DualMemory(best["memory"])
    samples = visa_split(config["data_root"], "test")
    expected = engine.evaluate_samples(model, memory, samples, config, torch.device("cpu"), "VisA")
    with pytest.warns(UserWarning, match="random test"):
        actual = engine.evaluate_checkpoint(path, {"output_dir": str(tmp_path / "reloaded")})
    assert actual["VisA"] == expected
    assert {value["model_version"] for value in actual.values()} == {"cvrpm_v5"}


def test_resume_restores_last_adapters_then_preserves_earlier_best_bank(selected_adapter_run, tmp_path, monkeypatch):
    config, path, _built = selected_adapter_run
    original_best = engine.load_checkpoint(path)
    original_last = engine.load_checkpoint(path.parent / "last.pt")
    resumed = copy.deepcopy(config)
    resumed["output_dir"] = str(tmp_path / "resumed")
    resumed["training"]["epochs"] = 3
    observed = []
    original_loss = CVRPM.loss
    original_evaluate = engine.evaluate_samples

    def loss(self, *args, **kwargs):
        if not observed:
            observed.append({name: value.clone() for name, value in self.head_state_dict().items()})
        return original_loss(self, *args, **kwargs)

    def evaluate(*args, **kwargs):
        result = original_evaluate(*args, **kwargs)
        result["metrics"]["i_auroc"] = result["metrics"]["p_auroc"] = .1
        return result

    monkeypatch.setattr(CVRPM, "loss", loss)
    monkeypatch.setattr(engine, "evaluate_samples", evaluate)
    with pytest.warns(UserWarning, match="random test"):
        output = engine.train(resumed, path.parent / "last.pt", skip_test=True)
    assert_tensors_equal(original_last["heads"], observed[0])
    final = engine.load_checkpoint(output)
    assert final["completed_epochs"] == 3 and final["selected_epoch"] == final["memory_epoch"] == 1
    assert_tensors_equal(original_best["heads"], final["heads"])
    for key in ("normal", "anomaly", "normal_ids", "anomaly_ids"):
        torch.testing.assert_close(original_best["memory"][key], final["memory"][key], rtol=0, atol=0)
    next_last = engine.load_checkpoint(output.parent / "last.pt")
    assert len(next_last["optimizer"]["param_groups"]) == 2
    assert any(not torch.equal(value, next_last["heads"][name]) for name, value in adapter_weights(observed[0]).items())


def test_adapter_structure_or_disabled_state_cannot_silently_resume_v5(selected_adapter_run, tmp_path):
    config, path, _built = selected_adapter_run
    for index, mutation in enumerate(({"enabled": False}, {"bottleneck_dim": 16})):
        changed = copy.deepcopy(config)
        changed["output_dir"] = str(tmp_path / f"incompatible_{index}")
        changed["backbone"]["adapter"].update(mutation)
        with pytest.raises(ValueError, match="architecture|backbone"):
            engine.train(changed, path, skip_test=True)


def test_legacy_v4_without_adapter_fields_keeps_single_optimizer_group_and_can_resume(tmp_path):
    config = adapter_config(tmp_path, enabled=False, epochs=1)
    with pytest.warns(UserWarning, match="random test"):
        path = engine.train(config, skip_test=True)
    legacy = engine.load_checkpoint(path.parent / "last.pt")
    assert legacy["model_version"] == "cvrpm_v4" and len(legacy["optimizer"]["param_groups"]) == 1

    def remove_new_metadata(checkpoint):
        checkpoint["config"]["backbone"].pop("adapter", None)
        for name in ("adapter_learning_rate", "adapter_min_lr", "loss_adapter_anchor"):
            checkpoint["config"]["training"].pop(name, None)
        for group in checkpoint["optimizer"]["param_groups"]:
            for name in ("group_name", "initial_lr", "min_lr"):
                group.pop(name, None)

    remove_new_metadata(legacy)
    remove_new_metadata(legacy["best_snapshot"])
    old_path = tmp_path / "legacy_v4.pt"
    torch.save(legacy, old_path)
    old_config = resolve_config(legacy["config"])
    assert not old_config["backbone"]["adapter"]["enabled"]
    resumed = copy.deepcopy(config)
    resumed["output_dir"] = str(tmp_path / "legacy_resumed")
    resumed["training"]["epochs"] = 2
    with pytest.warns(UserWarning, match="random test"):
        output = engine.train(resumed, old_path, skip_test=True)
    last = engine.load_checkpoint(output.parent / "last.pt")
    assert last["model_version"] == "cvrpm_v4" and len(last["optimizer"]["param_groups"]) == 1
    assert last["optimizer"]["param_groups"][0]["group_name"] == "task_heads"
    assert not adapter_weights(last["heads"])
    # The latest-epoch resume file carries the selected bank inside its best
    # snapshot; evaluate that matching snapshot, not unmatched latest weights.
    old_best_path = tmp_path / "legacy_v4_best.pt"
    torch.save(legacy["best_snapshot"], old_best_path)
    with pytest.warns(UserWarning, match="random test"):
        results = engine.evaluate_checkpoint(old_best_path, {"output_dir": str(tmp_path / "legacy_eval")})
    assert {value["model_version"] for value in results.values()} == {"cvrpm_v4"}
