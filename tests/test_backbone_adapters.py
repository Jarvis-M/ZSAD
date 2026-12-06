"""Task adapters must learn without changing or cutting gradients at frozen DINO blocks."""
import copy
import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

import cvrpm.backbone as backbone_module
from cvrpm.backbone import FrozenDINOv3, TinyBackbone


@pytest.fixture(autouse=True, scope="module")
def small_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def _tiny(adapter=True, **adapter_options):
    config = {"feature_dim": 16, "depth": 4, "layers": [1, 3], "seed": 5}
    if adapter:
        config["adapter"] = {"enabled": True, "bottleneck_dim": 4, "layers": [0, 2],
                             "scale": .1, "dropout": 0., "gradient_checkpointing": True,
                             **adapter_options}
    with pytest.warns(UserWarning, match="random test"):
        return TinyBackbone(config)


def _original_parameters(model):
    return {name: parameter for name, parameter in model.named_parameters()
            if not name.startswith("task_adapters.")}


def _nonzero_adapters(model):
    with torch.no_grad():
        for adapter in model.task_adapters.values():
            adapter.up.weight.normal_(0, .05)
            adapter.up.bias.normal_(0, .05)


def test_zero_initialized_adapter_is_exact_identity_and_defaults_compatible():
    baseline = _tiny(adapter=False)
    adapted = _tiny()
    image = torch.randn(2, 3, 32, 32)
    assert torch.equal(baseline(image), adapted(image))
    assert adapted(image).requires_grad
    assert adapted.adapter_regularization().requires_grad
    assert adapted.adapter_regularization().item() == 0
    assert not baseline(image).requires_grad
    assert baseline.adapter_regularization().item() == 0
    assert not baseline.task_adapters
    assert all(not parameter.requires_grad for parameter in _original_parameters(adapted).values())
    assert all(parameter.requires_grad for parameter in adapted.task_adapters.parameters())
    for name, parameter in _original_parameters(adapted).items():
        assert torch.equal(parameter, dict(baseline.named_parameters())[name])


def test_only_adapters_update_and_down_projection_learns_on_second_step():
    model = _tiny().train()
    originals = {name: parameter.detach().clone() for name, parameter in _original_parameters(model).items()}
    initial_down = model.task_adapters["0"].down.weight.detach().clone()
    initial_up = model.task_adapters["0"].up.weight.detach().clone()
    optimizer = torch.optim.SGD(model.task_adapters.parameters(), lr=.5)
    image = torch.randn(2, 3, 32, 32, requires_grad=True)
    target = torch.randn(2, 2, 4, 16)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(image), target) + .01 * model.adapter_regularization()
        loss.backward()
        adapter = model.task_adapters["0"]
        assert torch.isfinite(adapter.up.weight.grad).all()
        assert adapter.up.weight.grad.abs().sum() > 0
        if step == 0:
            assert adapter.down.weight.grad.count_nonzero() == 0
        else:
            assert adapter.down.weight.grad.abs().sum() > 0
        assert image.grad is None
        assert all(parameter.grad is None for parameter in _original_parameters(model).values())
        optimizer.step()
    assert not torch.equal(initial_up, model.task_adapters["0"].up.weight)
    assert not torch.equal(initial_down, model.task_adapters["0"].down.weight)
    assert all(torch.equal(originals[name], parameter) for name, parameter in _original_parameters(model).items())


def test_gradient_crosses_multiple_frozen_blocks_to_earlier_adapter():
    # Both exported features come after adapter zero, including two later blocks
    # with no adapters. Their frozen parameters must still pass input gradients.
    model = _tiny(layers=[0]).train()
    _nonzero_adapters(model)
    output = model(torch.randn(1, 3, 32, 32))[:, -1]
    (output * torch.randn_like(output)).sum().backward()
    assert model.task_adapters["0"].down.weight.grad.abs().sum() > 0
    assert model.task_adapters["0"].up.weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in _original_parameters(model).values())


def test_checkpoint_outputs_and_adapter_gradients_match_without_checkpoint():
    plain = _tiny(gradient_checkpointing=False).train()
    _nonzero_adapters(plain)
    checked = copy.deepcopy(plain)
    checked.gradient_checkpointing = True
    image = torch.randn(2, 3, 32, 32)
    target = torch.randn(2, 2, 4, 16)
    results = []
    for model in (plain, checked):
        output = model(image)
        loss = F.mse_loss(output, target) + model.adapter_regularization()
        loss.backward()
        results.append((output.detach(), {name: parameter.grad.clone() for name, parameter in model.task_adapters.named_parameters()}))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    for name, gradient in results[0][1].items():
        torch.testing.assert_close(gradient, results[1][1][name], rtol=1e-6, atol=1e-7)


def test_checkpoint_only_runs_in_training_with_gradients(monkeypatch):
    calls = []
    original_checkpoint = backbone_module.checkpoint

    def count_checkpoint(function, *args, **kwargs):
        calls.append(kwargs)
        return original_checkpoint(function, *args, **kwargs)

    monkeypatch.setattr(backbone_module, "checkpoint", count_checkpoint)
    model = _tiny(layers=[0]).train()
    image = torch.randn(1, 3, 32, 32)
    model(image)
    assert len(calls) == 3
    assert all(call["use_reentrant"] is False for call in calls)
    calls.clear()
    model.eval()
    model(image)
    assert not calls
    model.train()
    with torch.no_grad():
        output = model(image)
    assert not calls
    assert not output.requires_grad
    assert not model.adapter_regularization().requires_grad


def test_train_mode_only_enables_adapters_and_eval_is_reproducible():
    model = _tiny(dropout=.8).train()
    _nonzero_adapters(model)
    assert model.training
    assert all(adapter.training for adapter in model.task_adapters.values())
    assert all(not block.training for block in model.blocks)
    image = torch.randn(2, 3, 32, 32)
    assert not torch.equal(model(image), model(image))
    model.eval()
    assert torch.equal(model(image), model(image))
    assert all(not adapter.training for adapter in model.task_adapters.values())


def test_regularization_is_differentiable_and_tracks_latest_residual():
    model = _tiny().train()
    _nonzero_adapters(model)
    model(torch.randn(1, 3, 32, 32))
    penalty = model.adapter_regularization()
    assert penalty.item() > 0
    penalty.backward()
    assert model.task_adapters["0"].up.weight.grad.abs().sum() > 0
    with torch.no_grad():
        model(torch.randn(1, 3, 32, 32))
    assert not model.adapter_regularization().requires_grad


def _write_small_hf_checkpoint(directory):
    """Real official DINO attention, registers and RoPE, with small test weights."""
    from safetensors.torch import save_file
    width, depth = 32, 3
    config = dict(model_type="dinov3_vit", hidden_size=width, num_hidden_layers=depth,
                  num_attention_heads=2, intermediate_size=64, patch_size=16,
                  num_register_tokens=4, layer_norm_eps=1e-5, rope_theta=100.0,
                  query_bias=True, key_bias=False, value_bias=True)
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    tensors = {
        "embeddings.cls_token": torch.randn(1, 1, width),
        "embeddings.mask_token": torch.randn(1, 1, width),
        "embeddings.register_tokens": torch.randn(1, 4, width),
        "embeddings.patch_embeddings.weight": torch.randn(width, 3, 16, 16) * .01,
        "embeddings.patch_embeddings.bias": torch.randn(width) * .01,
        "norm.weight": torch.ones(width), "norm.bias": torch.zeros(width),
    }
    for index in range(depth):
        prefix = f"layer.{index}."
        for part in ("q", "k", "v", "o"):
            tensors[prefix + f"attention.{part}_proj.weight"] = torch.randn(width, width) * .01
            if part != "k":
                tensors[prefix + f"attention.{part}_proj.bias"] = torch.zeros(width)
        for part in (1, 2):
            tensors[prefix + f"norm{part}.weight"] = torch.ones(width)
            tensors[prefix + f"norm{part}.bias"] = torch.zeros(width)
            tensors[prefix + f"layer_scale{part}.lambda1"] = torch.ones(width) * .1
        for name, shape in (("up_proj.weight", (64, width)), ("up_proj.bias", (64,)),
                            ("down_proj.weight", (width, 64)), ("down_proj.bias", (width,))):
            tensors[prefix + "mlp." + name] = torch.randn(shape) * .01
    save_file(tensors, str(directory / "model.safetensors"))


def test_official_backbone_preserves_masks_registers_and_gradients(tmp_path):
    _write_small_hf_checkpoint(tmp_path)
    config = {"repo": str(Path(__file__).resolve().parents[1] / "DINOv3"),
              "weights": str(tmp_path), "arch": "auto", "layers": [0, 2]}
    baseline = FrozenDINOv3(config)
    model = FrozenDINOv3({**config, "adapter": {"enabled": True, "bottleneck_dim": 8,
                                              "layers": [0], "gradient_checkpointing": True}})
    image = torch.randn(1, 3, 32, 32)
    mask = torch.tensor([[True, False, False, False]])
    assert torch.equal(baseline(image, mask), model(image, mask))
    assert model(image, mask).shape == (1, 2, 4, 32)
    _nonzero_adapters(model)
    model.train()
    assert not model.encoder.training
    assert model.task_adapters["0"].training
    changed = image.clone()
    changed[:, :, :16, :16] += 100
    assert torch.equal(model(image, mask), model(changed, mask))
    output = model(image, mask)
    (output[:, -1] * torch.randn_like(output[:, -1])).sum().backward()
    assert model.task_adapters["0"].down.weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.encoder.parameters())
    assert model.encoder.n_storage_tokens == 4
    with torch.no_grad():
        assert not model(image, mask).requires_grad


def test_null_adapter_layers_default_to_exported_blocks():
    model = _tiny(layers=None)
    assert set(model.task_adapters) == {"1", "3"}


def _feature_backbone(kind, tmp_path):
    if kind == "tiny":
        return _tiny()
    _write_small_hf_checkpoint(tmp_path)
    return FrozenDINOv3({
        "repo": str(Path(__file__).resolve().parents[1] / "DINOv3"),
        "weights": str(tmp_path), "arch": "auto", "layers": [0, 2],
        "adapter": {"enabled": True, "bottleneck_dim": 8, "layers": [0, 2]},
    })


@pytest.mark.parametrize("kind", ["tiny", "official"])
def test_frozen_classification_stream_does_not_depend_on_adapters(kind, tmp_path):
    model = _feature_backbone(kind, tmp_path).train()
    image = torch.randn(2, 3, 32, 32, requires_grad=True)
    before = model.forward_features(image, adapt=False)
    _nonzero_adapters(model)
    adapted = model.forward_features(image, adapt=True)
    modes_before = {name: module.training for name, module in model.named_modules()}
    after = model.forward_features(image, adapt=False)
    assert {name: module.training for name, module in model.named_modules()} == modes_before
    assert set(after) == {"patch_tokens", "class_tokens"}
    assert after["patch_tokens"].shape == (2, 2, 4, model.feature_dim)
    assert after["class_tokens"].shape == (2, 2, model.feature_dim)
    for key in after:
        assert torch.equal(before[key], after[key])
        assert not after[key].requires_grad
        assert not torch.equal(adapted[key], after[key])
    # An independent classification head can train from these frozen features
    # while the segmentation adapters receive no classification gradients.
    head = torch.nn.Linear(model.feature_dim, 1)
    head(after["class_tokens"].mean(1)).sum().backward()
    assert head.weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.task_adapters.parameters())
    assert image.grad is None


@pytest.mark.parametrize("kind", ["tiny", "official"])
def test_frozen_feature_pass_preserves_segmentation_anchor_graph(kind, tmp_path):
    model = _feature_backbone(kind, tmp_path).train()
    _nonzero_adapters(model)
    image = torch.randn(1, 3, 32, 32)
    model.forward_features(image, adapt=True)
    previous = {key: adapter.last_regularization for key, adapter in model.task_adapters.items()}
    anchor = model.adapter_regularization()
    assert anchor.requires_grad and anchor.item() > 0
    model.forward_features(image, adapt=False)
    for key, adapter in model.task_adapters.items():
        assert adapter.last_regularization is previous[key]
    torch.testing.assert_close(anchor, model.adapter_regularization(), rtol=0, atol=0)
    anchor.backward()
    assert all(adapter.up.weight.grad.abs().sum() > 0 for adapter in model.task_adapters.values())
    assert all(parameter.grad is None for parameter in _original_parameters(model).values())


@pytest.mark.parametrize("kind", ["tiny", "official"])
def test_frozen_feature_pass_preserves_pre_attention_masking(kind, tmp_path):
    model = _feature_backbone(kind, tmp_path).train()
    _nonzero_adapters(model)
    image = torch.randn(1, 3, 32, 32)
    changed = image.clone()
    changed[:, :, :16, :16] = 1000
    mask = torch.tensor([[True, False, False, False]])
    first = model.forward_features(image, mask, adapt=False)
    second = model.forward_features(changed, mask, adapt=False)
    assert all(torch.equal(first[key], second[key]) for key in first)


@pytest.mark.parametrize("norm_name", [None, "cls_norm", "norm_cls"])
def test_official_class_features_match_native_norm_convention(norm_name, tmp_path):
    model = _feature_backbone("official", tmp_path)
    if norm_name is not None:
        separate_norm = torch.nn.LayerNorm(model.feature_dim, eps=1e-5)
        with torch.no_grad():
            separate_norm.weight.copy_(torch.linspace(.5, 2., model.feature_dim))
            separate_norm.bias.copy_(torch.linspace(-.2, .3, model.feature_dim))
        separate_norm.requires_grad_(False)
        model.encoder.cls_norm = separate_norm
        model.encoder.untie_cls_and_patch_norms = True
    image = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        native = model.encoder.get_intermediate_layers(image, n=model.layers, return_class_token=True)
    expected_patches = torch.stack([pair[0] for pair in native], dim=1)
    expected_classes = torch.stack([pair[1] for pair in native], dim=1)
    if norm_name == "norm_cls":
        # Alternate upstream naming, with the exact same separate CLS module.
        model.encoder.norm_cls = model.encoder.cls_norm
        model.encoder.cls_norm = None
    result = model.forward_features(image, adapt=False)
    assert torch.equal(expected_patches, result["patch_tokens"])
    assert torch.equal(expected_classes, result["class_tokens"])
    # Zero initialized adapters preserve both normalized feature streams.
    adapted = model.forward_features(image, adapt=True)
    assert torch.equal(result["patch_tokens"], adapted["patch_tokens"])
    assert torch.equal(result["class_tokens"], adapted["class_tokens"])


def test_tiny_class_feature_is_explicit_test_only_patch_mean():
    model = _tiny()
    features = model.forward_features(torch.randn(1, 3, 32, 32))
    assert torch.equal(features["class_tokens"], features["patch_tokens"].mean(dim=2))
