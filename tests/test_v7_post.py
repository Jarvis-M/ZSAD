"""Regression checks for the V7 post-encoder patch adapters and direct retrieval."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from cvrpm import dense_inference as dense
from cvrpm import engine
from cvrpm.config import ROOT, load_config, resolve_config
from cvrpm.model import CVRPM
from cvrpm.smoke import make_fixture


def tiny():
    return load_config(ROOT / "configs/v7_post.yaml", {
        "device": "cpu", "cpu_threads": 2, "image_size": 32,
        "backbone": {"arch": "tiny", "weights": "", "layers": [0, 1]},
        "model": {"hidden_dim": 16, "projection_dim": 16, "detail_width": 8,
                  "dropout": 0., "image_adapter_dim": 4, "post_seg_adapter_dim": 4},
        "training": {"epochs": 1, "batch_size": 4, "contrastive_samples": 16},
        "memory": {"bank_size": 8, "image_bank_size": 4, "patches_per_image": 4,
                   "coreset_candidates_per_category": 32, "calibration_samples": 32},
        "evaluation": {"batch_size": 4, "pixel_bins": 512},
    })


class TestV7Post(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(27)

    @torch.no_grad()
    def test_patch_mlp_no_skip_and_independent_classification(self):
        cfg = tiny()
        model = CVRPM(cfg).eval()
        self.assertEqual(len(model.encoder.task_adapters), 0)
        self.assertEqual(len(model.seg_patch_adapters), 2)
        images = torch.randn(2, 3, 32, 32)
        with patch.object(model.encoder, "forward_features", wraps=model.encoder.forward_features) as call:
            before = model(images)
            call.assert_called_once_with(images, adapt=False)
        for module in model.seg_patch_adapters:
            self.assertEqual([type(m) for m in module], [nn.LayerNorm, nn.Linear, nn.GELU, nn.Linear])
            module[-1].weight.zero_()
            module[-1].bias.zero_()
        inputs = []
        for module in model.adapters:
            module.register_forward_pre_hook(lambda m, x: inputs.append(x[0]))
        after = model(images)
        self.assertEqual(len(inputs), 2)
        self.assertTrue(all(torch.count_nonzero(t).item() == 0 for t in inputs))
        self.assertTrue(torch.equal(after["image_logits"], before["image_logits"]))
        self.assertTrue(torch.equal(after["image_embedding"], before["image_embedding"]))
        self.assertTrue(torch.equal(after["embedding"], model(images, task="embedding")["embedding"]))
        self.assertTrue(torch.equal(after["logits"], model(images, task="segmentation")["logits"]))

    @torch.no_grad()
    def test_four_layer_means_for_scores_and_both_memory_descriptors(self):
        cfg = tiny()
        cfg["backbone"].update(depth=4, layers=[0, 1, 2, 3])
        model = CVRPM(cfg).eval()
        self.assertIsInstance(model.context, nn.Identity)
        for key in ("layer_logits", "image_layer_logits"):
            self.assertNotIn(key, dict(model.named_parameters()))
            self.assertNotIn(key, model.state_dict())
        spatial, cls = [], []
        for module in model.adapters:
            module.register_forward_hook(lambda m, x, y: spatial.append(y))
        for module in model.image_adapters:
            module.register_forward_hook(lambda m, x, y: cls.append(F.normalize(y[:, 0], dim=1)))
        out = model(torch.randn(2, 3, 32, 32))
        torch.testing.assert_close(out["layer_weights"], torch.full((4,), .25))
        torch.testing.assert_close(out["embedding"], F.normalize(torch.stack(spatial).mean(0), dim=1))
        torch.testing.assert_close(out["image_embedding"], F.normalize(torch.stack(cls).mean(0), dim=1))
        torch.testing.assert_close(out["image_logits"], out["image_layer_logits"].mean(1))

    def test_legacy_post_checkpoint_preserves_learned_layer_weights(self):
        cfg = tiny()
        cfg["model"].pop("learn_layer_weights")
        cfg["model"]["use_multiscale_context"] = True
        legacy = CVRPM(resolve_config(cfg))
        heads = legacy.head_state_dict()
        self.assertIn("layer_logits", heads)
        self.assertIn("image_layer_logits", heads)
        self.assertIn("context.context_scale", heads)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            CVRPM(tiny()).load_head_state_dict(heads)

    def test_gradients_optimizer_and_snapshots(self):
        cfg = tiny()
        model = CVRPM(cfg).train()
        opt = engine.build_optimizer(model, cfg["training"])
        group = next(g for g in opt.param_groups if g["group_name"] == "backbone_adapters")
        group_ids = {id(p) for p in group["params"]}
        seg_keys = set(model.task_state_dict("segmentation"))
        cls_keys = set(model.task_state_dict("classification"))
        masks = torch.zeros(4, 1, 32, 32)
        masks[2:, :, :16, :16] = 1
        model.segmentation_loss(torch.randn(4, 3, 32, 32), masks)["loss"].backward()
        for name, param in model.named_parameters():
            if name.startswith("seg_patch_adapters."):
                self.assertIn(id(param), group_ids)
                self.assertIn(name, seg_keys)
                self.assertTrue(torch.isfinite(param.grad).all())
                self.assertGreater(param.grad.abs().sum().item(), 0)
            if name.startswith("encoder.") or name in cls_keys:
                self.assertIsNone(param.grad)

    def test_direct_branch_does_not_read_coarse_logits(self):
        cfg = tiny()
        class Bank:
            def score(self, embedding, head, fusion):
                assert fusion == "memory" and head.shape == (1, 1, 2, 2)
                return torch.tensor([[[[0.2, 0.9], [0.1, 0.7]]]]), torch.tensor([[[[1., 0.], [.5, 0.]]]])

        result = {"logits": torch.randn(1, 1, 8, 8), "embedding": torch.randn(1, 16, 2, 2)}
        bank = Bank()
        up = lambda x: F.interpolate(x, (32, 32), mode="bilinear", align_corners=False)
        with patch.object(dense, "transfer_correction", side_effect=AssertionError("legacy transfer")):
            direct, coverage = dense.pixel_scores(result, bank, cfg, "hybrid")
            fine, _ = dense.pixel_scores(result, None, cfg, "head")
            m, q = bank.score(None, torch.zeros(1, 1, 2, 2), "memory")
            torch.testing.assert_close(direct, (1 - 0.5 * up(q)) * fine + 0.5 * up(q * m))
            torch.testing.assert_close(coverage, up(q))
            self.assertTrue(torch.equal(direct[coverage == 0], fine[coverage == 0]))
            result["coarse_logits"] = torch.full_like(m, float("nan"))
            self.assertTrue(torch.equal(direct, dense.pixel_scores(result, bank, cfg, "hybrid")[0]))
            cfg["evaluation"]["blend"] = 0.
            self.assertTrue(torch.equal(fine, dense.pixel_scores(result, bank, cfg, "hybrid")[0]))
            del result["logits"]
            torch.testing.assert_close(dense.pixel_scores(result, bank, cfg, "memory")[0], up(m))

    def test_training_and_reload(self):
        with TemporaryDirectory() as temp:
            cfg = tiny()
            cfg.update(data_root=str(Path(temp) / "data"), output_dir=str(Path(temp) / "out"))
            make_fixture(cfg["data_root"])
            best = engine.train(cfg, skip_test=True)
            ck = engine.load_checkpoint(best)
            self.assertEqual(ck["config"]["evaluation"]["pixel_fusion"], "direct")
            self.assertFalse(ck["config"]["model"]["learn_layer_weights"])
            self.assertFalse({"layer_logits", "image_layer_logits"} & ck["heads"].keys())
            self.assertFalse(any(k.startswith("context.") for k in ck["heads"]))
            self.assertIn("seg_patch_adapters.0.1.weight", ck["heads"])
            self.assertIn("seg_patch_adapters.1.3.weight", ck["heads"])
            self.assertFalse(any(k.startswith("encoder.") for k in ck["heads"]))
            target = Path(temp) / "eval"
            rows = engine.evaluate_checkpoint(best, {
                "output_dir": str(target),
                "backbone": {"weights": "", "repo": str(Path(temp) / "moved-repo")},
            })
            self.assertEqual(set(rows), {"MockTarget"})
            self.assertEqual(rows["MockTarget"]["status"], "ok")
            self.assertEqual(ck["selected_epochs"], {"classification": 1, "segmentation": 1})
            self.assertEqual(ck["memory_epochs"], {"image": 1, "pixel": 1})
            self.assertIn("MockTarget", (target / "metrics.csv").read_text(encoding="utf-8-sig"))
            cfg["training"]["epochs"] = 2
            resumed = engine.train(cfg, resume=Path(cfg["output_dir"]) / "last.pt", skip_test=True)
            self.assertEqual(engine.load_checkpoint(resumed)["completed_epochs"], 2)


if __name__ == "__main__":
    unittest.main()
