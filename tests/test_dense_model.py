"""High-resolution detail decoding and preservation of independent classification."""
import copy

import pytest
import torch
from torch.nn import functional as F

from cvrpm.config import LEGACY_RECIPE, load_config, resolve_config
from cvrpm.model import CVRPM
from cvrpm.refinement import boundary_focal_loss


def config(dense=True):
    return load_config(LEGACY_RECIPE, overrides={
        "image_size": 32, "device": "cpu", "cpu_threads": 2,
        "backbone": {"arch": "tiny", "weights": "", "layers": [0, 1],
                     "adapter": {"enabled": True, "bottleneck_dim": 4}},
        "model": {"task_decoupling": True, "dense_refinement": dense, "evidence_adaptation": False,
                  "detail_width": 8, "hidden_dim": 16, "projection_dim": 16,
                  "image_adapter_dim": 4, "dropout": 0.},
        "training": {"contrastive_samples": 16},
    })


def make(dense=True):
    torch.set_num_threads(2)
    with pytest.warns(UserWarning):
        return CVRPM(config(dense))


def batch():
    images = torch.randn(4, 3, 32, 32)
    masks = torch.zeros(4, 1, 32, 32)
    masks[2:, :, 7:9, 8:24] = 1  # Thin real-mask geometry, not a whole patch.
    return images, masks, torch.tensor([0, 0, 1, 1])


def test_detail_decoder_identity_and_denser_geometry():
    net = make().eval()
    x, _, _ = batch()
    with torch.no_grad():
        out = net(x)
    assert net.architecture_version == 7
    assert out["logits"].shape == (4, 1, 8, 8)
    assert out["coarse_logits"].shape == (4, 1, 2, 2)
    assert out["embedding"].shape[-2:] == (2, 2)
    assert torch.count_nonzero(out["refinement_delta"]) == 0
    torch.testing.assert_close(out["logits"], F.interpolate(out["coarse_logits"], (8, 8), mode="bilinear", align_corners=False), atol=0, rtol=0)


def test_adding_decoder_does_not_change_classification_initialization_or_rng():
    torch.manual_seed(42)
    old = make(False).eval()
    after_old = torch.get_rng_state().clone()
    torch.manual_seed(42)
    new = make(True).eval()
    assert torch.equal(after_old, torch.get_rng_state())
    assert old.task_state_dict("classification").keys() == new.task_state_dict("classification").keys()
    for key, value in old.task_state_dict("classification").items():
        torch.testing.assert_close(value, new.task_state_dict("classification")[key], atol=0, rtol=0)
    x, _, _ = batch()
    with torch.no_grad():
        a, b = old(x), new(x)
    for key in ("image_logits", "image_embedding"):
        torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)


def test_crop_segmentation_objective_never_updates_image_parameters():
    net = make().train()
    x, masks, _ = batch()
    losses = net.segmentation_loss(x, masks)
    assert all(torch.isfinite(value) and value.ndim == 0 for value in losses.values())
    assert {"boundary_loss", "coarse_loss", "refinement_loss"} <= losses.keys()
    losses["loss"].backward()
    cls = set(net.task_state_dict("classification"))
    for name, parameter in net.named_parameters():
        if name in cls:
            assert parameter.grad is None, name
    assert net.detail_decoder.predict.weight.grad.abs().sum() > 0


def test_two_updates_train_details_and_remain_bounded():
    net = make().train()
    x, masks, labels = batch()
    optimizer = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=.01)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        losses = net.loss(x, masks, labels)
        torch.testing.assert_close(losses["loss"], losses["classification_loss"] + losses["segmentation_loss"])
        losses["loss"].backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
        optimizer.step()
    out = net(x)
    assert out["refinement_delta"].abs().max() <= 2
    assert out["refinement_delta"].abs().sum() > 0
    assert net.detail_decoder.rgb[0].weight.grad.abs().sum() > 0


def test_boundary_supervision_is_finite_and_empty_masks_are_differentiable_zero():
    logits = torch.zeros(2, 1, 16, 16, requires_grad=True)
    empty = boundary_focal_loss(logits, torch.zeros_like(logits))
    assert empty == 0
    empty.backward()
    masks = torch.zeros_like(logits)
    masks[:, :, 4:6, 3:12] = 1
    loss = boundary_focal_loss(logits, masks)
    assert loss > 0
    loss.backward()
    assert logits.grad.abs().sum() > 0


def test_old_config_does_not_silently_enable_detail_decoder():
    old = copy.deepcopy(config())
    old["model"].pop("dense_refinement")
    old["memory"].pop("crop_views")
    restored = resolve_config(old)
    assert not restored["model"]["dense_refinement"]
    assert restored["memory"]["crop_views"] == 0
