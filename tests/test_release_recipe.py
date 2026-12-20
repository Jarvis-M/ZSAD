"""Verify the shipped entry points build the v7 recipe and its real branches."""
import pytest
import torch

from cvrpm.config import ROOT, load_config
from cvrpm.engine import model_version
from cvrpm.model import CVRPM, CosineAnomalyHead


@pytest.mark.parametrize("recipe", [None, ROOT / "configs/default.yaml", ROOT / "configs/v7_post.yaml"])
def test_release_recipe_builds_v7_post_for_twenty_epochs(recipe):
    current = load_config(recipe)
    assert model_version(current) == "cvrpm_v7"
    assert current == load_config()
    assert current["training"]["epochs"] == 20
    assert current["backbone"]["arch"] == "vitl16"
    assert current["image_size"] == 512
    assert current["training"]["batch_size"] == 24
    assert current["backbone"]["adapter"]["enabled"] is False
    assert current["model"]["post_seg_adapter_dim"] == 64
    assert current["model"]["learn_layer_weights"] is False
    assert current["model"]["use_multiscale_context"] is False
    assert current["output_dir"] == str(ROOT / "runs/cvrpm_v7_post_no_mlf_20epochs")
    assert current["evaluation"]["pixel_fusion"] == "direct"
    assert current["evaluation"]["exclude_visa"] is True
    assert current["evaluation"]["fusion"] == "hybrid"

    # Exercise the configured architecture without redistributing Large weights.
    config = load_config(recipe, overrides={
        "image_size": 32, "device": "cpu", "cpu_threads": 2,
        "backbone": {"arch": "tiny", "weights": "", "layers": [0, 1],
                     "adapter": {"bottleneck_dim": 4}},
        "model": {"hidden_dim": 16, "projection_dim": 16, "detail_width": 8,
                  "image_adapter_dim": 4, "dropout": 0.},
        "training": {"contrastive_samples": 16},
    })
    torch.set_num_threads(2)
    with pytest.warns(UserWarning, match="random test"):
        model = CVRPM(config)

    assert model_version(model) == "cvrpm_v7"
    assert len(model.seg_patch_adapters) == len(model.image_adapters) == 2
    assert len(model.encoder.task_adapters) == 0
    assert isinstance(model.image_heads[0], CosineAnomalyHead)
    assert model.image_heads[0].prototypes.shape[0] == 2
    assert hasattr(model, "detail_decoder")
    assert isinstance(model.context, torch.nn.Identity)
    assert not {"layer_logits", "image_layer_logits", "uniform_layer_weights"} & model.state_dict().keys()
    assert not any(k.startswith("context.") for k in model.state_dict())
    assert not hasattr(model, "image_evidence")
    assert not hasattr(model, "pixel_memory_projector")

    images = torch.randn(4, 3, 32, 32)
    masks = torch.zeros(4, 1, 32, 32)
    masks[2:, :, :16, :16] = 1
    output = model(images)
    torch.testing.assert_close(output["layer_weights"], torch.full((2,), 0.5))
    torch.testing.assert_close(output["image_logits"], output["image_layer_logits"].mean(1))
    assert output["image_embedding"].shape == (4, model.encoder.feature_dim)
    assert output["embedding"].shape == (4, 16, 2, 2)
    assert output["logits"].shape[-2:] == (8, 8)
    assert not {"memory_embedding", "image_evidence_weights", "styled_image_logits", "descriptor_schema"} & output.keys()

    losses = model.loss(images, masks, torch.tensor([0, 0, 1, 1]))
    assert torch.isfinite(losses["loss"])
    assert not {"region_rank_loss", "normal_tail_loss", "prototype_diversity_loss",
                "image_style_loss", "style_consistency_loss"} & losses.keys()
