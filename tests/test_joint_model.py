"""Single-stage objectives, cross-image contrast, spatial invariance and reload."""
from __future__ import annotations

import pytest
import torch

from cvrpm.model import (
    CVRPM, balanced_focal_loss, cross_image_contrastive_loss,
    imagewise_standardize, local_residual, pool_image_logits,
)


def small_config(**model_overrides):
    # Independently specify test dimensions rather than importing experiment defaults.
    return {
        "backbone": {"arch": "tiny", "feature_dim": 16, "depth": 2, "layers": [0, 1]},
        "model": {"hidden_dim": 16, "projection_dim": 16, "dropout": 0.,
                  "context_dilations": [1, 2], **model_overrides},
        "training": {"contrastive_samples": 32, "loss_aux": .25},
        "evaluation": {"topk_fraction": .25},
        "memory": {"normal_max_coverage": .05, "anomaly_min_coverage": .5},
    }


def small_model(**model_overrides):
    with pytest.warns(UserWarning, match="random test features"):
        return CVRPM(small_config(**model_overrides))


def image_batch():
    generator = torch.Generator().manual_seed(11)
    images = torch.randn(4, 3, 64, 64, generator=generator)
    masks = torch.zeros(4, 1, 64, 64)
    masks[2:, :, :32, :32] = 1
    images[2:, :, :32, :32] += 2
    return images, masks, torch.tensor([0, 0, 1, 1])


def test_forward_and_eval_are_deterministic_and_normalized():
    torch.manual_seed(1)
    model = small_model().eval()
    images, _, _ = image_batch()
    with torch.no_grad():
        a, b = model(images), model(images)
    assert a["logits"].shape == (4, 1, 4, 4)
    assert a["aux_logits"].shape == (4, 2, 1, 4, 4)
    assert a["embedding"].shape == (4, 16, 4, 4)
    assert a["logits"].dtype == torch.float32
    torch.testing.assert_close(a["embedding"].norm(dim=1), torch.ones(4, 4, 4), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(a["layer_weights"].sum(), torch.tensor(1.))
    for key in a:
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)


def test_joint_loss_updates_all_heads_but_never_the_backbone():
    torch.manual_seed(2)
    model = small_model().train()
    assert not model.encoder.training
    images, masks, labels = image_batch()
    original = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    encoder = {name: p.detach().clone() for name, p in model.encoder.named_parameters()}
    losses = model.loss(images, masks, labels)
    assert set(losses) == {"loss", "pixel_loss", "dice_loss", "image_loss", "contrastive_loss", "aux_loss"}
    assert all(value.ndim == 0 and torch.isfinite(value) for value in losses.values())
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.005)
    losses["loss"].backward()
    for name, parameter in model.named_parameters():
        if name.startswith("encoder."):
            assert parameter.grad is None
        else:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
    optimizer.step()
    assert any(not torch.equal(original[name], parameter) for name, parameter in model.named_parameters() if parameter.requires_grad)
    for name, parameter in model.encoder.named_parameters():
        torch.testing.assert_close(encoder[name], parameter, rtol=0, atol=0)


@pytest.mark.parametrize("normal", [True, False])
def test_one_class_training_batch_remains_finite(normal):
    model = small_model().train()
    images = torch.randn(1, 3, 32, 32)
    masks = torch.full((1, 1, 32, 32), 0. if normal else 1.)
    losses = model.loss(images, masks, torch.tensor([0 if normal else 1]))
    assert torch.isfinite(losses["loss"])
    assert losses["contrastive_loss"] == 0
    if normal:
        assert losses["dice_loss"] == 0
    losses["loss"].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_instance_normalization_removes_channelwise_style_offset_and_scale():
    torch.manual_seed(4)
    features = torch.randn(2, 8, 8, 8)
    offset = torch.randn(2, 8, 1, 1) * 12
    scale = torch.rand(2, 8, 1, 1) + 1
    torch.testing.assert_close(imagewise_standardize(features), imagewise_standardize(features * scale + offset), atol=3e-6, rtol=3e-6)
    assert torch.equal(imagewise_standardize(torch.ones(1, 3, 4, 4)), torch.zeros(1, 3, 4, 4))


def test_local_residual_excludes_center_and_handles_borders():
    features = torch.zeros(1, 1, 3, 3)
    features[0, 0, 1, 1] = 8
    residual = local_residual(features)
    assert residual[0, 0, 1, 1] == 8
    assert residual[0, 0, 0, 0] == pytest.approx(-8 / 3)
    assert torch.equal(local_residual(torch.ones(1, 3, 5, 5)), torch.zeros(1, 3, 5, 5))
    assert torch.equal(local_residual(torch.ones(1, 3, 1, 1)), torch.zeros(1, 3, 1, 1))


def test_raw_logit_image_pooling_keeps_gradient_when_sigmoid_would_saturate():
    logits = torch.tensor([[[[100., 99.], [98., 97.]]]], requires_grad=True)
    pooled = pool_image_logits(logits, .5)
    torch.testing.assert_close(pooled, torch.tensor([99.5]))
    torch.nn.functional.binary_cross_entropy_with_logits(pooled, torch.zeros(1)).backward()
    assert logits.grad[0, 0, 0, 0] > .4
    assert logits.grad[0, 0, 0, 1] > .4


def test_contrastive_loss_needs_different_image_positives_and_negatives():
    embedding = torch.randn(1, 8, 2, 2, requires_grad=True)
    coverage = torch.tensor([[[[0., 0.], [1., 1.]]]])
    loss = cross_image_contrastive_loss(embedding, coverage)
    assert loss == 0
    loss.backward()
    assert embedding.grad is not None and torch.equal(embedding.grad, torch.zeros_like(embedding))
    # Same class vectors across images should beat a class-swapped arrangement.
    features = torch.tensor([[[[1., 0.]], [[0., 1.]]], [[[1., 0.]], [[0., 1.]]]], requires_grad=True)
    masks = torch.tensor([[[[0., 1.]]], [[[0., 1.]]]])
    swapped = masks.clone()
    swapped[1] = masks[1].flip(-1)
    good = cross_image_contrastive_loss(features, masks, max_samples=4)
    bad = cross_image_contrastive_loss(features, swapped, max_samples=4)
    assert good < bad
    good.backward()
    assert torch.isfinite(features.grad).all()


def test_tiny_lesions_are_never_contrastive_normal_patches():
    # The touched low-coverage vector must not participate as a normal key.
    features = torch.randn(2, 8, 1, 2, requires_grad=True)
    coverage = torch.tensor([[[[.001, 1.]]], [[[0., 1.]]]])
    touched = coverage > 0
    loss = cross_image_contrastive_loss(features, coverage, contains_anomaly=touched)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.equal(features.grad[0, :, 0, 0], torch.zeros(8))
    assert features.grad.abs().sum() > 0


def test_contrastive_loss_excludes_duplicate_source_images_in_batch():
    features = torch.randn(2, 8, 1, 2, requires_grad=True)
    coverage = torch.tensor([[[[0., 1.]]], [[[0., 1.]]]])
    duplicate = cross_image_contrastive_loss(features, coverage, image_ids=torch.tensor([9, 9]))
    assert duplicate == 0
    unique = cross_image_contrastive_loss(features, coverage, image_ids=torch.tensor([9, 10]))
    assert torch.isfinite(unique) and unique > 0
    unique.backward()
    assert torch.isfinite(features.grad).all()


def test_balanced_focal_preserves_tiny_anomaly_gradient():
    logits = torch.zeros(1, 1, 32, 32, requires_grad=True)
    targets = torch.zeros_like(logits)
    targets[0, 0, 0, 0] = 1
    balanced_focal_loss(logits, targets).backward()
    assert logits.grad[0, 0, 0, 0] < 0
    assert logits.grad[0, 0, 0, 1] > 0
    assert logits.grad[0, 0, 0, 0].abs() > logits.grad[0, 0, 0, 1].abs() * 100


def test_head_checkpoint_roundtrip_and_legacy_rejection():
    torch.manual_seed(7)
    model = small_model().eval()
    restored = small_model().eval()
    state = model.head_state_dict()
    assert not any(key.startswith("encoder.") for key in state)
    restored.load_head_state_dict(state)
    images, _, _ = image_batch()
    with torch.no_grad():
        a, b = model(images), restored(images)
    for key in a:
        torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
    with pytest.raises(ValueError, match="single-stage"):
        restored.load_head_state_dict({"estimator.mean.weight": torch.ones(1)})


@pytest.mark.parametrize("flag", ["use_instance_norm", "use_local_residual", "use_multiscale_context"])
def test_ablation_flags_disable_branches_without_breaking_training(flag):
    torch.manual_seed(8)
    full = small_model().eval()
    torch.manual_seed(8)
    ablated = small_model(**{flag: False}).eval()
    images, masks, labels = image_batch()
    with torch.no_grad():
        actual = ablated(images)
        original = full(images)
    assert actual["logits"].shape == original["logits"].shape
    assert not torch.equal(actual["logits"], original["logits"])
    assert torch.isfinite(ablated.loss(images, masks, labels)["loss"])
