"""Best-epoch selection, 20-epoch joint training, immutable inference, exact resume."""
import copy
import csv
import json

import pytest
import torch

from cvrpm.config import LEGACY_RECIPE, load_config
from cvrpm.engine import (augment_pair, bounded_score, evaluate_checkpoint, evaluate_samples,
                          load_checkpoint, sampling_weights, train)
from cvrpm.smoke import make_fixture


def tiny_config(tmp_path, epochs=2):
    data = tmp_path / "data"
    make_fixture(data)
    return load_config(LEGACY_RECIPE, overrides={
        "data_root": str(data), "output_dir": str(tmp_path / "model"), "image_size": 32,
        "device": "cpu", "cpu_threads": 2,
        "backbone": {"arch": "tiny", "weights": "", "layers": [0, 1], "adapter": {"enabled": False}},
        "model": {"hidden_dim": 16, "projection_dim": 16, "dropout": 0., "context_dilations": [1, 2], "task_decoupling": False, "dense_refinement": False, "evidence_adaptation": False},
        "training": {"epochs": epochs, "batch_size": 4, "contrastive_samples": 16,
                     "learning_rate": .002, "min_lr": .00002, "augmentation": False},
        "memory": {"strategy": "global", "bank_size": 8, "patches_per_image": 4, "cache_per_category_per_label": 32,
                   "coreset_candidates_per_category": 32, "calibration_samples": 32},
        "evaluation": {"pixel_bins": 512, "batch_size": 4, "fusion": "memory", "blend": .25},
    })


@pytest.fixture
def trained(tmp_path):
    config = tiny_config(tmp_path)
    with pytest.warns(UserWarning, match="random test"):
        best = train(config)
    return config, best


def test_selected_epoch_finalization_and_reload_match(trained, tmp_path):
    config, best = trained
    saved = load_checkpoint(best)
    assert saved["model_version"] == "cvrpm_v4"
    assert saved["stage"] == "final"
    assert saved["memory"]["train_only"] is True
    assert saved["config"]["evaluation"]["fusion"] == "memory"
    assert saved["selection_fusion"] == "memory"
    assert saved["selection_protocol"] == "dataset_test_v2"
    assert saved["memory_epoch"] == saved["selected_epoch"]
    assert len(saved["history"]) == 2
    assert {row["stage"] for row in saved["history"]} == {"joint"}
    assert {row["validation"]["fusion"] for row in saved["history"]} == {"memory"}
    assert saved["selection_score"] == max(row["selection_score"] for row in saved["history"])
    assert saved["selected_epoch"] == saved["epoch"] + 1
    assert all(not key.startswith("encoder.") for key in saved["heads"])
    expected = json.loads((best.parent / "metrics.json").read_text())
    with pytest.warns(UserWarning):
        actual = evaluate_checkpoint(best, {"output_dir": str(tmp_path / "reload")})
    assert actual == expected
    assert set(actual) == {"VisA", "MockTarget"}
    assert all(actual["MockTarget"]["metrics"][key] is not None for key in ("i_auroc", "i_ap", "p_auroc", "p_pro"))
    assert {result["fusion"] for result in actual.values()} == {"memory"}
    for result in actual.values():
        assert result["split"] == "test"
        assert not {"categories", "macro", "pooled"} & result.keys()
    with (best.parent / "metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        assert reader.fieldnames == ["dataset", "split", "I-AUROC", "I-AP", "P-AUROC", "P-PRO", "images", "note"]
    assert len(rows) == 2 and {row["dataset"] for row in rows} == {"VisA", "MockTarget"}
    assert {row["split"] for row in rows} == {"test"}
    with pytest.raises(FileExistsError, match="resume"):
        train(config)


@pytest.mark.parametrize("name", ["best.pt", "last.pt"])
def test_resume_new_output_retains_selected_weights(trained, tmp_path, name):
    config, best = trained
    resumed = copy.deepcopy(config)
    resumed["output_dir"] = str(tmp_path / ("resume_" + name))
    source = load_checkpoint(best.parent / name)
    with pytest.warns(UserWarning):
        result = train(resumed, best.parent / name, skip_test=True)
    final = load_checkpoint(result)
    assert final["stage"] == "final" and final["completed_epochs"] == 2
    assert final["best_score"] >= load_checkpoint(best)["best_score"] - 1e-7
    if name == "last.pt":
        for key, value in source["best_snapshot"]["heads"].items():
            assert torch.equal(value, final["heads"][key])


def test_legacy_ten_epochs_and_actual_ten_epoch_loop(tmp_path):
    defaults = load_config(LEGACY_RECIPE)
    assert defaults["training"]["epochs"] == 10
    assert defaults["evaluation"]["fusion"] == "hybrid"
    assert "reconstruction_epochs" not in defaults["training"]
    config = tiny_config(tmp_path, epochs=10)
    with pytest.warns(UserWarning):
        best = train(config, skip_test=True)
    final = load_checkpoint(best)
    assert final["completed_epochs"] == 10
    assert [row["epoch"] for row in final["history"]] == list(range(1, 11))
    assert 1 <= final["selected_epoch"] <= 10
    assert final["selection_score"] == max(row["selection_score"] for row in final["history"])
    assert final["memory_epoch"] == final["selected_epoch"]
    assert final["selection_protocol"] == "dataset_test_v2"
    assert all(row["validation"]["fusion"] == "memory" for row in final["history"])
    assert final["history"][-1]["loss"] < final["history"][0]["loss"]


def test_v3_resume_and_config_are_explicitly_rejected(tmp_path):
    old = tmp_path / "old.pt"
    torch.save({"format_version": 1}, old)
    with pytest.raises(ValueError, match="Old two-stage weights"):
        load_checkpoint(old)
    with pytest.raises(ValueError, match="Old two-stage configurations"):
        load_config(LEGACY_RECIPE, overrides={"training": {"reconstruction_epochs": 10}})


def test_resume_rejects_different_geometry(trained):
    config, best = trained
    config = copy.deepcopy(config)
    config["image_size"] = 64
    with pytest.raises(ValueError, match="image_size"):
        train(config, best)


@pytest.mark.parametrize("key,value", [("fusion", "head"), ("topk_fraction", .5), ("blend", .5)])
def test_resume_rejects_changed_selection_protocol(trained, tmp_path, key, value):
    config, best = trained
    config = copy.deepcopy(config)
    config["output_dir"] = str(tmp_path / f"changed_{key}")
    config["evaluation"][key] = value
    with pytest.raises(ValueError, match=f"evaluation {key} differs"):
        train(config, best)


def test_each_epoch_builds_only_train_memory_and_saves_the_matching_best(tmp_path, monkeypatch):
    """A worse later epoch must not replace either the selected head or its bank."""
    import cvrpm.engine as engine
    from cvrpm.data import visa_split

    config = tiny_config(tmp_path, epochs=2)
    train_paths = {sample.path for sample in visa_split(config["data_root"], "train")}
    validation_paths = {sample.path for sample in visa_split(config["data_root"], "test")}
    original_extract = engine.extract_train_cache
    original_build = engine.DualMemory.build
    original_evaluate = engine.evaluate_samples
    extractions, built_heads, validated = [], [], []

    def extract(model, samples, options, device):
        paths = {sample.path for sample in samples}
        assert paths == train_paths and paths.isdisjoint(validation_paths)
        if extractions:
            # The first best is already self-contained before the next epoch's bank refresh.
            intermediate = engine.load_checkpoint(tmp_path / "model" / "best.pt")
            assert intermediate["stage"] == "joint"
            assert intermediate["memory_epoch"] == 1
            assert intermediate["memory"]["test_epoch"] == 1
        extractions.append(paths)
        return original_extract(model, samples, options, device)

    def build(cls, model, cache, options, device, seed=42):
        memory = original_build(model, cache, options, device, seed)
        built_heads.append({key: value.clone() for key, value in model.head_state_dict().items()})
        memory.state["test_epoch"] = len(built_heads)
        return memory

    def evaluate(model, memory, samples, options, device, dataset, save_dir=None, fusion=None):
        assert dataset == "VisA" and {sample.path for sample in samples} == validation_paths
        assert fusion == "memory" and memory is not None
        assert memory.state["test_epoch"] == len(validated) + 1
        metrics = original_evaluate(model, memory, samples, options, device, dataset, save_dir, fusion)
        assert metrics["fusion"] == "memory"
        # Controlled validation rankings distinguish best-epoch bookkeeping from model quality.
        value = [.9, .6][len(validated)]
        metrics["metrics"]["i_auroc"] = value
        metrics["metrics"]["p_auroc"] = value
        validated.append(value)
        return metrics

    monkeypatch.setattr(engine, "extract_train_cache", extract)
    monkeypatch.setattr(engine.DualMemory, "build", classmethod(build))
    monkeypatch.setattr(engine, "evaluate_samples", evaluate)
    with pytest.warns(UserWarning, match="random test"):
        path = train(config, skip_test=True)
    selected = load_checkpoint(path)
    last = load_checkpoint(path.parent / "last.pt")
    assert len(extractions) == len(built_heads) == len(validated) == 2
    assert selected["selected_epoch"] == selected["memory_epoch"] == 1
    assert selected["memory"]["test_epoch"] == 1
    assert last["epoch"] == 1 and last["best_snapshot"]["memory"]["test_epoch"] == 1
    for key, value in built_heads[0].items():
        assert torch.equal(value, selected["heads"][key])
    assert any(not torch.equal(built_heads[0][key], built_heads[1][key]) for key in built_heads[0])


def test_memory_evaluation_is_independent_of_classifier_head_logits(trained):
    from cvrpm.data import ImageDataset, discover_datasets
    from cvrpm.memory import DualMemory
    from cvrpm.model import CVRPM

    config, best = trained
    selected = load_checkpoint(best)
    with pytest.warns(UserWarning, match="random test"):
        model = CVRPM(config).eval()
    model.load_head_state_dict(selected["heads"])
    memory = DualMemory(selected["memory"])
    samples = discover_datasets(config["data_root"])["MockTarget"]
    images = torch.stack([ImageDataset(samples, config["image_size"])[i]["image"] for i in range(len(samples))])
    with torch.no_grad():
        before = model(images)
    baseline = evaluate_samples(model, memory, samples, config, torch.device("cpu"), "MockTarget")
    with torch.no_grad():
        model.head.prototypes.zero_()
        model.head.bias.fill_(20)
        after = model(images)
    assert not torch.equal(before["logits"], after["logits"])
    assert torch.equal(before["embedding"], after["embedding"])
    changed = evaluate_samples(model, memory, samples, config, torch.device("cpu"), "MockTarget")
    assert baseline["metrics"] == changed["metrics"]


def test_old_v4_head_default_cannot_silently_bypass_retrieval(trained, tmp_path):
    config, best = trained
    legacy = load_checkpoint(best)
    legacy["config"]["evaluation"]["fusion"] = "head"
    legacy["selection_fusion"] = "head"
    path = tmp_path / "old_head_selected_v4.pt"
    torch.save(legacy, path)
    retrieval_output = tmp_path / "old_head_selected_retrieval"
    with pytest.warns(UserWarning, match="random test"):
        retrieved = evaluate_checkpoint(path, {"output_dir": str(retrieval_output)})
    assert {value["fusion"] for value in retrieved.values()} == {"memory"}
    provenance = json.loads((retrieval_output / "evaluation_provenance.json").read_text())
    assert provenance["selection_fusion"] == "head" and provenance["evaluation_fusion"] == "memory"
    legacy.pop("memory")
    torch.save(legacy, path)
    with pytest.raises(ValueError, match="matching source TRAIN memories"):
        evaluate_checkpoint(path, {"output_dir": str(tmp_path / "missing_bank")})
    with pytest.warns(UserWarning, match="random test"):
        explicit_head = evaluate_checkpoint(path, {"output_dir": str(tmp_path / "explicit_head"), "evaluation": {"fusion": "head"}})
    assert {value["fusion"] for value in explicit_head.values()} == {"head"}


def test_balancing_gives_equal_category_class_mass():
    from cvrpm.data import Sample
    from pathlib import Path
    samples = [Sample(Path(str(i)), None, label, cat, "VisA", "train")
               for cat, label, count in [("a", 0, 100), ("a", 1, 10), ("b", 0, 8), ("b", 1, 2)]
               for i in range(count)]
    weights = sampling_weights(samples)
    for cat in ("a", "b"):
        for label in (0, 1):
            mask = torch.tensor([s.category == cat and s.label == label for s in samples])
            assert weights[mask].sum() == pytest.approx(1.)


def test_paired_flips_preserve_image_mask_alignment():
    images = torch.zeros(8, 3, 8, 8)
    images[:, :, 1:3, 2:5] = 1
    masks = images[:, :1].clone()
    changed, mask = augment_pair(images, masks)
    assert torch.equal(changed[:, :1], mask)
    assert changed.sum() == images.sum()


def test_score_mapping_preserves_large_logit_order_without_hard_clipping():
    logits = torch.tensor([-1000., -100., -20., 0., 20., 100., 1000.])
    scores = bounded_score(logits)
    assert (scores.diff() > 0).all()
    assert (scores > 0).all() and (scores < 1).all()


def test_dataset_metrics_combine_categories_once_instead_of_macro_average(tmp_path, monkeypatch):
    """Two individually perfect categories have pooled AUROC=.75, not macro=1."""
    from pathlib import Path
    import cvrpm.engine as engine
    from cvrpm.data import Sample
    from cvrpm.metrics import MetricAccumulator

    config = tiny_config(tmp_path)
    config["evaluation"]["fusion"] = "head"
    labels = torch.tensor([0, 1, 0, 1])
    samples = [Sample(Path(f"{index}.png"), None, int(labels[index]), "a" if index < 2 else "b", "Combined", "test")
               for index in range(4)]
    images = torch.arange(4, dtype=torch.float32).reshape(4, 1, 1, 1).repeat(1, 3, 1, 1)
    masks = torch.zeros(4, 1, 32, 32)
    masks[[1, 3], :, :16, :16] = 1
    batch = {"image": images, "mask": masks, "label": labels,
             "pixel_valid": torch.ones(4, dtype=torch.bool), "index": torch.arange(4)}
    monkeypatch.setattr(engine, "loader", lambda *_args, **_kwargs: [batch])
    created = []

    class CountingAccumulator(MetricAccumulator):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

    class FixedModel(torch.nn.Module):
        def forward(self, tensor):
            return {"logits": tensor[:, :1].expand(-1, -1, 2, 2),
                    "embedding": torch.zeros(len(tensor), 16, 2, 2)}

    monkeypatch.setattr(engine, "MetricAccumulator", CountingAccumulator)
    result = evaluate_samples(FixedModel(), None, samples, config, torch.device("cpu"), "Combined")
    assert len(created) == 1
    assert result["metrics"]["i_auroc"] == pytest.approx(.75)
    assert result["metrics"]["i_ap"] == pytest.approx(5 / 6)
    assert result["metrics"]["counts"]["images"] == 4
    assert not {"categories", "macro", "pooled"} & result.keys()


def test_evaluation_rejects_training_records_even_when_explicitly_passed(trained):
    from cvrpm.data import visa_split
    from cvrpm.model import CVRPM

    config, _best = trained
    samples = visa_split(config["data_root"], "train")
    with pytest.warns(UserWarning, match="random test"):
        model = CVRPM(config)
    with pytest.raises(ValueError, match="test"):
        evaluate_samples(model, None, samples, config, torch.device("cpu"), "VisA", fusion="head")


def test_old_selection_protocol_cannot_resume_but_weights_can_be_retested(trained, tmp_path):
    config, best = trained
    old = load_checkpoint(best)
    old.pop("selection_protocol", None)
    path = tmp_path / "old_metric_protocol.pt"
    torch.save(old, path)
    resumed = copy.deepcopy(config)
    resumed["output_dir"] = str(tmp_path / "old_metric_resume")
    with pytest.raises(ValueError, match="protocol|metric"):
        train(resumed, path, skip_test=True)
    with pytest.warns(UserWarning, match="random test"):
        results = evaluate_checkpoint(path, {"output_dir": str(tmp_path / "old_metric_retest")})
    assert results["VisA"]["metrics"]["i_ap"] is not None
    assert not {"categories", "macro", "pooled"} & results["VisA"].keys()
