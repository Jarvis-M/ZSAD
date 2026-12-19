import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from cvrpm.data import ImageDataset, Sample, discover_datasets, evaluation_split, visa_split


def image(path, value=100):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((8, 8, 3), value, dtype=np.uint8)).save(path)
    return path


def mask(path, value=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.zeros((8, 8), dtype=np.uint8)
    values[2:6, 2:6] = value
    Image.fromarray(values).save(path)
    return path


def visa_csv(root, rows):
    path = root / "VisA" / "split_csv" / "2cls_highshot.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["object", "split", "label", "image", "mask"])
        writer.writerows(rows)


def test_visa_uses_official_highshot_instead_of_one_class_metadata(tmp_path):
    image(tmp_path / "VisA" / "source" / "normal.png")
    image(tmp_path / "VisA" / "source" / "defect.png")
    image(tmp_path / "VisA" / "source" / "test.png")
    mask(tmp_path / "VisA" / "source" / "mask.png")
    (tmp_path / "VisA" / "meta.json").write_text(json.dumps({"train": {"wrong": []}}))
    visa_csv(tmp_path, [
        ["source", "train", "normal", "source/normal.png", ""],
        ["source", "train", "anomaly", "source/defect.png", "source/mask.png"],
        ["source", "test", "normal", "source/test.png", ""],
    ])
    train = visa_split(tmp_path, "train")
    test = visa_split(tmp_path, "test")
    assert [sample.label for sample in train] == [0, 1]
    assert {sample.path for sample in train}.isdisjoint(sample.path for sample in test)
    assert train[1].mask_path.name == "mask.png"
    assert discover_datasets(tmp_path)["VisA"] == test


def test_visa_requires_real_anomaly_mask_and_rejects_overlap(tmp_path):
    image(tmp_path / "VisA" / "defect.png")
    visa_csv(tmp_path, [["source", "train", "anomaly", "defect.png", "missing.png"]])
    with pytest.raises(FileNotFoundError, match="missing.png"):
        visa_split(tmp_path, "train")
    visa_csv(tmp_path, [
        ["source", "train", "normal", "defect.png", ""],
        ["source", "test", "normal", "defect.png", ""],
    ])
    with pytest.raises(ValueError, match="Duplicated VisA"):
        visa_split(tmp_path, "train")


def test_visa_never_falls_back_to_one_class_split(tmp_path):
    (tmp_path / "VisA" / "split_csv").mkdir(parents=True)
    (tmp_path / "VisA" / "split_csv" / "1cls.csv").write_text("unusable")
    with pytest.raises(FileNotFoundError, match="2cls_highshot"):
        visa_split(tmp_path, "train")


def test_unannotated_anomaly_is_not_a_normal_pixel_mask(tmp_path):
    good = image(tmp_path / "BrainMRI" / "test" / "good" / "good.png")
    bad = image(tmp_path / "BrainMRI" / "test" / "defect" / "bad.png")
    image(tmp_path / "BrainMRI" / "train" / "good" / "train.png")
    samples = discover_datasets(tmp_path)["BrainMRI"]
    assert len(samples) == 2
    dataset = ImageDataset(samples, 16)
    by_name = {s.path.name: dataset[i] for i, s in enumerate(samples)}
    assert by_name[good.name]["pixel_valid"] is True
    assert by_name[bad.name]["pixel_valid"] is False
    assert by_name[bad.name]["label"] == 1
    assert by_name[good.name]["mask"].sum() == 0


def test_raw_dagm_uses_official_test_labels(tmp_path):
    category = tmp_path / "DAGM" / "Class1"
    image(category / "Test" / "0001.PNG")
    image(category / "Test" / "0002.PNG")
    image(category / "Train" / "0003.PNG")
    mask(category / "Test" / "Label" / "0002_label.PNG", 255)
    (category / "Test" / "Label" / "Labels.txt").write_text(
        "1\n0001\t0\t0001.PNG\t0\t0\n0002\t1\t0002.PNG\t0\t0002_label.PNG\n"
    )
    samples = discover_datasets(tmp_path)["DAGM"]
    assert len(samples) == 2
    assert [sample.label for sample in samples] == [0, 1]
    assert samples[1].mask_path.name == "0002_label.PNG"
    assert all(sample.category == "Class1" for sample in samples)


def test_industrial_mask_name_and_defect_resolution(tmp_path):
    category = tmp_path / "MVTec-AD" / "bottle"
    image(category / "test" / "crack" / "000.png")
    image(category / "test" / "hole" / "000.png")
    mask(category / "ground_truth" / "crack" / "000_mask.png", 255)
    mask(category / "ground_truth" / "hole" / "000_mask.png", 255)
    samples = discover_datasets(tmp_path)["MVTec-AD"]
    assert len(samples) == 2
    assert all(s.path.parent.name == s.mask_path.parent.name for s in samples)


def test_binary_class_index_mask_preserves_visa_positive_value_one(tmp_path):
    source = image(tmp_path / "source.png")
    annotation = mask(tmp_path / "mask.png", 1)
    sample = Sample(source, annotation, 1, "category", "VisA")
    result = ImageDataset([sample], (16, 24))[0]
    assert result["image"].shape == (3, 16, 24)
    assert result["mask"].shape == (1, 16, 24)
    assert set(result["mask"].unique().tolist()) == {0.0, 1.0}
    assert torch.isfinite(result["image"]).all()


def test_paired_jpeg_masks_threshold_compression_artifacts(tmp_path):
    image(tmp_path / "Kvasir" / "images" / "lesion.jpg")
    annotation = tmp_path / "Kvasir" / "masks" / "lesion.jpg"
    annotation.parent.mkdir(parents=True)
    values = np.full((8, 8), 4, dtype=np.uint8)
    values[2:6, 2:6] = 252
    Image.fromarray(values).save(annotation, quality=100)
    samples = discover_datasets(tmp_path)["Kvasir"]
    assert len(samples) == 1 and samples[0].label == 1
    result = ImageDataset(samples, 8)[0]
    assert result["mask"].sum() == 16


def test_unknown_image_label_remains_unavailable(tmp_path):
    source = image(tmp_path / "unlabeled" / "test" / "scan.png")
    samples = discover_datasets(tmp_path)["unlabeled"]
    assert samples[0].label is None
    result = ImageDataset(samples, 8)[0]
    assert result["label"] == -1
    assert result["pixel_valid"] is False


def test_unknown_test_class_folders_are_not_assumed_anomalous(tmp_path):
    image(tmp_path / "unknown" / "test" / "class_a" / "a.png")
    image(tmp_path / "unknown" / "test" / "class_b" / "b.png")
    samples = discover_datasets(tmp_path)["unknown"]
    assert len(samples) == 2
    assert all(sample.label is None for sample in samples)


def test_no_fallback_to_unsplit_paired_images_or_labeled_all_data(tmp_path):
    image(tmp_path / "OtherPaired" / "images" / "lesion.png")
    mask(tmp_path / "OtherPaired" / "masks" / "lesion.png", 255)
    image(tmp_path / "Unsplit" / "good" / "healthy.png")
    image(tmp_path / "Unsplit" / "defect" / "bad.png")
    with pytest.warns(UserWarning, match="No explicit test split") as captured:
        discovered = discover_datasets(tmp_path)
    assert len(captured) == 2
    assert discovered == {"OtherPaired": [], "Unsplit": []}


def test_kvasir_explicit_exception_uses_all_paired_images(tmp_path):
    from cvrpm.data import evaluation_split
    root = tmp_path / "Kvasir"
    for name in ("a", "b"):
        image(root / "images" / f"{name}.png")
        mask(root / "masks" / f"{name}.png", 255)
    samples = discover_datasets(tmp_path)["Kvasir"]
    assert len(samples) == 2 and all(s.label == 1 and s.pixel_valid for s in samples)
    assert evaluation_split(samples, "Kvasir") == "all"
    with pytest.raises(ValueError, match="except Kvasir"):
        evaluation_split(samples, "OtherPaired")


def test_metadata_all_is_not_a_test_partition(tmp_path):
    root = tmp_path / "Dataset"
    image(root / "images" / "1.png")
    (root / "meta.json").write_text(json.dumps({"all": {"scan": [{
        "img_path": "images/1.png", "mask_path": "", "anomaly": 0,
    }]}}))
    with pytest.warns(UserWarning, match="No explicit test split"):
        assert discover_datasets(tmp_path)["Dataset"] == []


def test_metadata_explicit_test_resolves_flat_files_and_excludes_train(tmp_path):
    root = tmp_path / "Renamed"
    image(root / "images" / "train.png")
    image(root / "images" / "test.png")
    mask(root / "masks" / "test.png", 255)
    entry = lambda name, label: {"img_path": f"OldRoot/images/{name}.png", "mask_path": "OldRoot/masks/test.png" if label else "", "anomaly": label}
    (root / "meta.json").write_text(json.dumps({
        "train": {"organ": [entry("train", 0)]},
        "test": {"organ": [entry("test", 1)]},
    }))
    samples = discover_datasets(tmp_path)["Renamed"]
    assert len(samples) == 1 and samples[0].path.name == "test.png"
    assert samples[0].split == "test" and samples[0].mask_path.name == "test.png"


def test_metadata_test_cannot_smuggle_train_paths_or_overlap(tmp_path):
    root = tmp_path / "Dataset"
    image(root / "train" / "bad.png")
    entry = {"img_path": "train/bad.png", "mask_path": "", "anomaly": 1}
    (root / "meta.json").write_text(json.dumps({"test": {"scan": [entry]}}))
    with pytest.warns(UserWarning, match="non-test directory"):
        assert discover_datasets(tmp_path)["Dataset"] == []
    image(root / "images" / "shared.png")
    entry["img_path"] = "images/shared.png"
    (root / "meta.json").write_text(json.dumps({"train": {"scan": [entry]}, "test": {"scan": [entry]}}))
    with pytest.warns(UserWarning, match="both test and a non-test"):
        assert discover_datasets(tmp_path)["Dataset"] == []


def test_dtd_synthetic_discovers_all_categories_test_only(tmp_path):
    for category in ("Blotchy_099", "Woven_001"):
        root = tmp_path / "DTD-Synthetic" / category
        image(root / "test" / "good" / "000.png")
        image(root / "test" / "bad" / "001.png")
        mask(root / "ground_truth" / "bad" / "001_mask.png", 255)
        image(root / "train" / "good" / "002.png")
    samples = discover_datasets(tmp_path)["DTD-Synthetic"]
    assert len(samples) == 4
    assert {sample.category for sample in samples} == {"Blotchy_099", "Woven_001"}
    assert all(sample.split == "test" and "test" in sample.path.parts for sample in samples)
    assert sum(sample.label == 1 for sample in samples) == 2
    assert all(sample.mask_path is not None for sample in samples if sample.label == 1)


def test_nested_non_test_folders_under_test_are_excluded(tmp_path):
    root = tmp_path / "Dataset"
    image(root / "test" / "good" / "0.png")
    image(root / "test" / "train" / "good" / "1.png")
    image(root / "test" / "validation" / "defect" / "2.png")
    samples = discover_datasets(tmp_path)["Dataset"]
    assert len(samples) == 1 and samples[0].path.name == "0.png"


@pytest.mark.parametrize("name", ["CVC-ColonDB", "CVC-ClinicDB"])
def test_cvc_all_pairs_use_actual_masks_for_image_labels(tmp_path, name):
    root = tmp_path / name
    image(root / "images" / "a.png")
    image(root / "images" / "b.png")
    mask(root / "masks" / "a.png", 0)
    mask(root / "masks" / "b.png", 1)
    samples = discover_datasets(tmp_path)[name]
    assert len(samples) == 2
    assert [sample.label for sample in samples] == [0, 1]
    assert all(sample.path.parent.name == "images" and sample.pixel_valid for sample in samples)
    assert evaluation_split(samples, name) == "all"


@pytest.mark.parametrize("problem", ["missing", "different_name", "extra"])
def test_cvc_all_requires_strict_one_to_one_same_name_masks(tmp_path, problem):
    root = tmp_path / "CVC-ColonDB"
    image(root / "images" / "a.png")
    (root / "masks").mkdir()
    if problem == "different_name":
        mask(root / "masks" / "a_mask.png", 255)
    if problem == "extra":
        mask(root / "masks" / "a.png", 255)
        mask(root / "masks" / "orphan.png", 255)
    with pytest.warns(UserWarning, match="strictly matching images/masks"):
        assert discover_datasets(tmp_path)[root.name] == []


@pytest.mark.parametrize("name", ["CVC-ColonDB", "CVC-ClinicDB"])
def test_cvc_explicit_test_pairs_take_priority_over_all_images(tmp_path, name):
    root = tmp_path / name
    image(root / "images" / "unused.png")
    mask(root / "masks" / "unused.png", 255)
    image(root / "test" / "images" / "selected.png")
    mask(root / "test" / "masks" / "selected.png", 255)
    samples = discover_datasets(tmp_path)[name]
    assert len(samples) == 1 and samples[0].path.name == "selected.png"
    assert evaluation_split(samples, name) == "test"


@pytest.mark.parametrize("name", ["CVC-ColonDB", "CVC-ClinicDB"])
def test_cvc_metadata_test_takes_priority_and_does_not_override_mask_labels(tmp_path, name):
    root = tmp_path / name
    image(root / "images" / "unused.png")
    mask(root / "masks" / "unused.png", 0)
    image(root / "images" / "selected.png")
    mask(root / "masks" / "selected.png", 255)
    (root / "meta.json").write_text(json.dumps({"test": {"colon": [{
        "img_path": "images/selected.png", "mask_path": "masks/selected.png", "anomaly": 0,
    }]}}))
    samples = discover_datasets(tmp_path)[name]
    assert len(samples) == 1 and samples[0].path.name == "selected.png"
    assert samples[0].label == 1 and evaluation_split(samples, name) == "test"


def test_cvc_invalid_explicit_test_does_not_fall_back_to_all(tmp_path):
    root = tmp_path / "CVC-ClinicDB"
    image(root / "images" / "complete.png")
    mask(root / "masks" / "complete.png", 255)
    image(root / "test" / "images" / "missing.png")
    (root / "test" / "masks").mkdir()
    with pytest.warns(UserWarning, match="strictly matching images/masks"):
        assert discover_datasets(tmp_path)[root.name] == []


@pytest.mark.parametrize("splits", [("test", "all"), ("train",), ("val",)])
def test_cvc_rejects_mixed_or_training_evaluation_splits(tmp_path, splits):
    samples = [Sample(tmp_path / f"{index}.png", None, None, "colon", "CVC-ColonDB", split)
               for index, split in enumerate(splits)]
    with pytest.raises(ValueError, match="single declared test or all"):
        evaluation_split(samples, "CVC-ColonDB")
