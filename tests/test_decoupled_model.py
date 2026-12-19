"""Independent task parameters, gradients, scores and snapshot composition."""
import copy

import pytest
import torch

from cvrpm.config import LEGACY_RECIPE, load_config, resolve_config
from cvrpm.model import CVRPM


def config():
    return load_config(LEGACY_RECIPE, overrides={
        "image_size": 32, "device": "cpu", "cpu_threads": 2,
        "backbone": {"arch": "tiny", "weights": "", "layers": [0, 1],
                     "adapter": {"enabled": True, "bottleneck_dim": 4}},
        "model": {"task_decoupling": True, "dense_refinement": False, "evidence_adaptation": False, "hidden_dim": 16, "projection_dim": 16,
                  "image_adapter_dim": 4, "dropout": 0.},
        "training": {"contrastive_samples": 16},
    })


def model():
    torch.set_num_threads(2)
    with pytest.warns(UserWarning):
        return CVRPM(config())


def batch():
    images = torch.randn(4, 3, 32, 32)
    masks = torch.zeros(4, 1, 32, 32)
    masks[2:, :, :16, :16] = 1
    return images, masks, torch.tensor([0, 0, 1, 1])


@pytest.mark.parametrize("task,opposite", [("classification", "segmentation"), ("segmentation", "classification")])
def test_task_gradients_do_not_update_the_other_branch(task, opposite):
    net = model().train()
    x, masks, labels = batch()
    losses = net.loss(x, masks, labels)
    assert net.architecture_version == 6
    torch.testing.assert_close(losses["loss"], losses["classification_loss"] + losses["segmentation_loss"])
    losses[f"{task}_loss"].backward()
    other = set(net.task_state_dict(opposite))
    own = set(net.task_state_dict(task))
    assert own and other and not own & other
    nonzero = False
    for name, parameter in net.named_parameters():
        if name in other or (name.startswith("encoder.") and not name.startswith("encoder.task_adapters.")):
            assert parameter.grad is None or torch.count_nonzero(parameter.grad) == 0, name
        elif name in own and parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()
            nonzero |= bool(parameter.grad.abs().sum() > 0)
    assert nonzero


def test_independent_predictions_and_composite_checkpoint_are_exact():
    net = model().eval()
    x, _, _ = batch()
    cls_state = net.task_state_dict("classification")
    seg_state = net.task_state_dict("segmentation")
    with torch.no_grad():
        original = net(x)
        # All segmentation parameters can change without changing image scores.
        for name, parameter in net.named_parameters():
            if name in seg_state:
                parameter.add_(.01)
        changed_seg = net(x)
        torch.testing.assert_close(original["image_logits"], changed_seg["image_logits"], rtol=0, atol=0)
        torch.testing.assert_close(original["image_embedding"], changed_seg["image_embedding"], rtol=0, atol=0)
        net.load_task_state_dict(seg_state, "segmentation")
        for name, parameter in net.named_parameters():
            if name in cls_state:
                parameter.add_(.02)
        changed_cls = net(x)
        torch.testing.assert_close(original["logits"], changed_cls["logits"], rtol=0, atol=0)
        torch.testing.assert_close(original["embedding"], changed_cls["embedding"], rtol=0, atol=0)
        net.load_head_state_dict({**cls_state, **seg_state})
        restored = net(x)
    for key in ("image_logits", "image_embedding", "logits", "embedding"):
        torch.testing.assert_close(original[key], restored[key], rtol=0, atol=0)
    with pytest.raises(ValueError, match="Incompatible classification"):
        net.load_task_state_dict(seg_state, "classification")


def test_legacy_checkpoint_cannot_silently_enable_decoupled_tasks():
    old = copy.deepcopy(config())
    old["model"].pop("task_decoupling")
    old["memory"].pop("strategy")
    restored = resolve_config(old)
    assert not restored["model"]["task_decoupling"]
    assert restored["memory"]["strategy"] == "global"
