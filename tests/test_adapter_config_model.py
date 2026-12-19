"""Task-adapter configuration and small checkpoint safety contracts."""
import copy

import pytest
import torch

from cvrpm.config import LEGACY_RECIPE, load_config, resolve_config
from cvrpm.model import CVRPM


def adapter_config():
    return load_config(LEGACY_RECIPE, overrides={
        "image_size": 32, "device": "cpu",
        "backbone": {"arch": "tiny", "weights": "", "layers": [0, 1],
                     "adapter": {"enabled": True, "bottleneck_dim": 4}},
        "model": {"hidden_dim": 16, "projection_dim": 16, "dropout": 0., "task_decoupling": False, "dense_refinement": False, "evidence_adaptation": False},
    })


def test_internal_adapter_and_legacy_checkpoint_config_are_distinct():
    current = load_config(LEGACY_RECIPE)
    assert current["backbone"]["adapter"]["enabled"]
    assert current["training"]["adapter_learning_rate"] < current["training"]["learning_rate"]
    legacy = copy.deepcopy(current)
    legacy["backbone"].pop("adapter")
    for key in ("adapter_learning_rate", "adapter_min_lr", "loss_adapter_anchor"):
        legacy["training"].pop(key)
    resolved = resolve_config(legacy)
    assert not resolved["backbone"]["adapter"]["enabled"]
    assert "adapter" not in legacy["backbone"]  # No mutation of loaded metadata.


@pytest.mark.parametrize("change", [
    {"enabled": "yes"}, {"bottleneck_dim": 0}, {"bottleneck_dim": True},
    {"layers": []}, {"layers": [1, 0]}, {"layers": [0, 0]},
    {"layers": [False]}, {"scale": 0}, {"scale": float("nan")},
    {"dropout": 1}, {"gradient_checkpointing": 1},
])
def test_invalid_adapter_configuration_fails_before_training(change):
    with pytest.raises(ValueError, match="adapter"):
        load_config(LEGACY_RECIPE, overrides={"backbone": {"adapter": change}})


def test_adapter_state_roundtrip_keeps_base_out_and_missing_adapter_fails():
    config = adapter_config()
    with pytest.warns(UserWarning):
        model, restored = CVRPM(config).eval(), CVRPM(config).eval()
    assert model.architecture_version == 5
    with torch.no_grad():
        for name, parameter in model.encoder.task_adapters.named_parameters():
            if "up" in name:
                parameter.add_(.01)
    state = model.head_state_dict()
    assert any(key.startswith("encoder.task_adapters.") for key in state)
    assert not any(key.startswith("encoder.") and not key.startswith("encoder.task_adapters.") for key in state)
    restored.load_head_state_dict(state)
    images = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        torch.testing.assert_close(model(images)["embedding"], restored(images)["embedding"], atol=0, rtol=0)
    # A checkpoint is a snapshot, not a CPU alias of the live module.
    saved = {key: value.clone() for key, value in state.items()}
    with torch.no_grad():
        next(model.encoder.task_adapters.parameters()).add_(1)
    assert all(torch.equal(state[key], value) for key, value in saved.items())
    missing = {key: value for key, value in state.items() if not key.startswith("encoder.task_adapters.")}
    with pytest.raises(ValueError, match="trained token adapters"):
        restored.load_head_state_dict(missing)


def test_anchor_loss_penalizes_actual_residual_and_has_gradients():
    config = adapter_config()
    with pytest.warns(UserWarning):
        model = CVRPM(config).train()
    x = torch.randn(2, 3, 32, 32)
    masks = torch.zeros(2, 1, 32, 32)
    masks[1, :, :16, :16] = 1
    initial = model.loss(x, masks, torch.tensor([0, 1]))
    assert initial["adapter_anchor_loss"] == 0
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.01)
    initial["loss"].backward()
    optimizer.step()
    model.zero_grad(set_to_none=True)
    losses = model.loss(x, masks, torch.tensor([0, 1]))
    assert losses["adapter_anchor_loss"] > 0
    losses["adapter_anchor_loss"].backward()
    grads = [p.grad for p in model.encoder.task_adapters.parameters() if p.grad is not None]
    assert grads and sum(grad.abs().sum() for grad in grads) > 0
    assert all(torch.isfinite(grad).all() for grad in grads)
