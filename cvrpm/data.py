"""Strict test-split adapters and an explicit distinction between absent and zero masks.

VisA always uses the official two-class high-shot CSV, never ``meta.json``
(the latter often describes the incompatible one-class split). Target datasets
are read only for evaluation. Kvasir uses all paired images.
CVC-ColonDB/CVC-ClinicDB prefer a real test partition and otherwise use
all strictly paired images. Every other target still
requires a test partition. VisA TRAIN remains available separately through
:func:`visa_split` for optimization and source-memory construction.
"""
from __future__ import annotations

import csv
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
NORMAL_NAMES = {"good", "ok", "normal", "healthy", "negative", "no", "non-anomaly", "non_anomaly"}
ANOMALY_NAMES = {"defect", "anomaly", "abnormal", "anomalous", "positive", "yes", "tumor"}
MASK_DIRECTORIES = {"ground_truth", "masks", "mask", "label", "labels", "annotations"}
CVC_PAIRED_DATASETS = frozenset({"cvc-colondb", "cvc-clinicdb"})


@dataclass(frozen=True)
class Sample:
    path: Path
    mask_path: Path | None
    label: int | None
    category: str
    dataset: str
    split: str = "test"

    @property
    def pixel_valid(self) -> bool:
        # A known normal image has an implicit all-zero mask. An anomalous image
        # with no annotation must never be interpreted as all-zero ground truth.
        return self.label == 0 or self.mask_path is not None


def _images(directory: Path) -> list[Path]:
    return sorted(
        (p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: p.as_posix().lower(),
    )


def _binary_mask(values: np.ndarray, path: Path) -> np.ndarray:
    if values.ndim == 3:
        values = values[..., :3].max(axis=-1)
    # Kvasir's masks here are JPEGs. Compression leaves small nonzero values
    # around white lesions; >0 would incorrectly label background artifacts.
    # VisA instead stores integer class IDs (including 1), requiring >0.
    return values >= 128 if path.suffix.lower() in {".jpg", ".jpeg"} else values > 0


def _child(directory: Path, name: str) -> Path | None:
    """Find a direct child directory, independently of its spelling/case."""
    if not directory.is_dir():
        return None
    return next((p for p in directory.iterdir() if p.is_dir() and p.name.lower() == name.lower()), None)


def _relative_file(root: Path, value: str, *, required: bool = True) -> Path | None:
    value = value.strip().replace("\\", "/")
    if not value:
        if required:
            raise ValueError(f"Empty image path in metadata under {root}")
        return None
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Metadata path escapes dataset directory: {value}")
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"Dataset file does not exist: {path}")
        return None
    return path


def _visa_root(data_root: str | Path) -> Path:
    root = Path(data_root).resolve()
    if (root / "split_csv").is_dir():
        return root
    visa = _child(root, "visa")
    if visa is None:
        raise FileNotFoundError(f"VisA directory was not found under {root}")
    return visa


def visa_split(data_root: str | Path, split: str) -> list[Sample]:
    """Read official ``2cls_highshot.csv`` with no synthesized split fallback."""
    if split not in {"train", "test"}:
        raise ValueError("VisA split must be 'train' or 'test'")
    root = _visa_root(data_root)
    csv_path = root / "split_csv" / "2cls_highshot.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Required official VisA split missing: {csv_path}. "
            "The one-class meta.json/1cls.csv split cannot replace 2cls_highshot."
        )
    samples: list[Sample] = []
    seen: dict[str, str] = {}
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required_columns = {"object", "split", "label", "image", "mask"}
        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(f"VisA CSV must contain columns {sorted(required_columns)}")
        for line, row in enumerate(reader, 2):
            row_split = row["split"].strip().lower()
            label_text = row["label"].strip().lower()
            if row_split not in {"train", "test"} or label_text not in {"normal", "anomaly"}:
                raise ValueError(f"Invalid VisA split or label at {csv_path}:{line}")
            key = row["image"].strip().replace("\\", "/").lower()
            if key in seen:
                raise ValueError(f"Duplicated VisA image in splits {seen[key]} and {row_split}: {key}")
            seen[key] = row_split
            if row_split != split:
                continue
            label = int(label_text == "anomaly")
            image = _relative_file(root, row["image"])
            mask = _relative_file(root, row["mask"], required=bool(label))
            samples.append(Sample(image, mask, label, row["object"].strip(), root.name, split))
    if not samples:
        raise ValueError(f"No VisA {split} samples in {csv_path}")
    return samples


def _mask_index(directory: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for path in _images(directory):
        key = path.stem.lower()
        for suffix in ("_mask", "_segmentation", "_label"):
            if key.endswith(suffix):
                key = key[:-len(suffix)]
                break
        index.setdefault(key, []).append(path)
    return index


def _choose_mask(index: dict[str, list[Path]], image: Path, defect: str | None = None) -> Path | None:
    options = index.get(image.stem.lower(), [])
    if defect and len(options) > 1:
        matching = [p for p in options if defect.lower() in {x.lower() for x in p.parts}]
        if matching:
            options = matching
    if len(options) > 1:
        raise ValueError(f"Ambiguous masks for {image}: {options}")
    return options[0] if options else None


def _dagm(root: Path) -> list[Sample] | None:
    samples: list[Sample] = []
    found = False
    for category in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name):
        test_root = _child(category, "test")
        labels = _child(test_root, "label") if test_root else None
        label_file = labels / "Labels.txt" if labels else None
        if label_file is None or not label_file.is_file():
            continue
        found = True
        records: dict[str, tuple[int, Path | None]] = {}
        # Original DAGM starts with a one-line class number, followed by TAB
        # separated ID, binary label, image filename, unused field, mask name.
        for line_number, line in enumerate(label_file.read_text(encoding="utf-8-sig").splitlines(), 1):
            fields = line.split()
            if len(fields) < 3:
                continue
            if fields[1] not in {"0", "1"}:
                raise ValueError(f"Invalid DAGM label at {label_file}:{line_number}")
            label = int(fields[1])
            mask_name = fields[4] if len(fields) > 4 else "0"
            mask = _relative_file(labels, mask_name) if label and mask_name != "0" else None
            records[fields[2].lower()] = label, mask
        for image in _images(test_root):
            if labels in image.parents:
                continue
            if image.name.lower() not in records:
                raise ValueError(f"Missing DAGM image label for {image}")
            label, mask = records[image.name.lower()]
            samples.append(Sample(image.resolve(), mask, label, category.name, root.name))
    return samples if found else None


def _test_layout(root: Path) -> list[Sample] | None:
    """MVTec/BTAD/MPDD and the flat medical test/good, test/defect layouts."""
    top_test = _child(root, "test")
    category_roots = [root] if top_test else sorted((p for p in root.iterdir() if p.is_dir()))
    samples: list[Sample] = []
    found = False
    for category_root in category_roots:
        test_root = _child(category_root, "test")
        if test_root is None:
            continue
        found = True
        category = root.name if category_root == root else category_root.name
        paired = _paired_test_segmentation(test_root, root.name, category)
        if paired is not None:
            samples.extend(paired)
            continue
        mask_roots = [p for p in category_root.iterdir() if p.is_dir() and p.name.lower() in MASK_DIRECTORIES]
        index: dict[str, list[Path]] = {}
        for mask_root in mask_roots:
            for key, values in _mask_index(mask_root).items():
                index.setdefault(key, []).extend(values)
        for image in _images(test_root):
            relative = image.relative_to(test_root)
            if any(part.lower() in MASK_DIRECTORIES | {"train", "training", "val", "validation"}
                   for part in relative.parts[:-1]):
                continue
            defect = relative.parts[0] if len(relative.parts) > 1 else None
            defect_name = defect.lower() if defect else ""
            mask = _choose_mask(index, image, defect) if defect_name not in NORMAL_NAMES else None
            normal_sibling = any(
                p.is_dir() and p.name.lower() in NORMAL_NAMES for p in test_root.iterdir()
            )
            industrial_layout = root.name.lower() in {"mvtec-ad", "mvtec_ad", "mvtec", "btad", "mpdd", "dtd-synthetic"}
            if defect_name in NORMAL_NAMES:
                label = 0
            elif defect_name in ANOMALY_NAMES or mask is not None:
                label = 1
            elif defect and (industrial_layout or normal_sibling):
                label = 1
            else:
                # test/class_a, test/class_b may be ordinary classes, not
                # anomaly labels. Preserve unknown labels without guessing.
                label = None
            samples.append(Sample(image.resolve(), mask, label, category, root.name))
    return samples if found else None


def _paired_test_segmentation(test_root: Path, dataset: str, category: str, split: str = "test",
                              strict_names: bool = False) -> list[Sample] | None:
    """Read paired images/masks without changing legacy matching by default.

    The CVC-only strict option requires identical relative filenames, including
    their extensions, and rejects missing, duplicate or unmatched annotations.
    """
    image_root = _child(test_root, "images")
    mask_root = _child(test_root, "masks")
    if image_root is None or mask_root is None:
        return None
    image_paths = _images(image_root)
    if strict_names:
        def by_relative_name(paths: list[Path], directory: Path) -> dict[str, Path]:
            result = {}
            for path in paths:
                key = path.relative_to(directory).as_posix().casefold()
                if key in result:
                    raise ValueError(f"Duplicate CVC relative filename: {path}")
                result[key] = path
            return result

        images_by_name = by_relative_name(image_paths, image_root)
        masks_by_name = by_relative_name(_images(mask_root), mask_root)
        if images_by_name.keys() != masks_by_name.keys():
            missing = sorted(images_by_name.keys() - masks_by_name.keys())
            unmatched = sorted(masks_by_name.keys() - images_by_name.keys())
            raise ValueError(f"CVC requires strictly matching images/masks filenames; "
                             f"missing masks={missing[:5]}, unmatched masks={unmatched[:5]}")
    else:
        index = _mask_index(mask_root)
    samples = []
    for image in image_paths:
        mask = (masks_by_name[image.relative_to(image_root).as_posix().casefold()] if strict_names
                else _choose_mask(index, image))
        if mask is None:
            label = None
        else:
            # Derive an image label only from its actual paired annotation.
            with Image.open(mask) as annotation:
                label = int(_binary_mask(np.asarray(annotation), mask).any())
        samples.append(Sample(image.resolve(), mask, label, category, dataset, split))
    return samples


def evaluation_split(samples: Sequence[Sample], dataset: str) -> str:
    """Validate the shared population policy without allowing general all/train fallback."""
    expected = "all" if dataset.lower() == "kvasir" else "test"
    if dataset.lower() in CVC_PAIRED_DATASETS and samples:
        splits = {sample.split.lower() for sample in samples}
        if len(splits) != 1 or not splits.issubset({"test", "all"}):
            raise ValueError("CVC evaluation requires a single declared test or all split")
        expected = next(iter(splits))
    if any(sample.split.lower() != expected or sample.dataset.lower() != dataset.lower() for sample in samples):
        raise ValueError("Evaluation accepts only declared test samples, except Kvasir all paired images "
                         "and explicitly allowed CVC paired all images")
    return expected


def _metadata(root: Path) -> list[Sample] | None:
    """Use only an explicitly declared metadata test partition; tolerate renamed roots."""
    metadata = root / "meta.json"
    if not metadata.is_file():
        return None
    content = json.loads(metadata.read_text(encoding="utf-8-sig"))
    if "test" not in content:
        return None
    groups = content["test"]
    if not isinstance(groups, dict):
        raise ValueError(f"Expected category -> sample lists in {metadata}")

    def resolve(value: str, required: bool) -> Path | None:
        if not value:
            if required:
                raise ValueError(f"Empty required path in {metadata}")
            return None
        normalized = value.replace("\\", "/").strip("/")
        options = [normalized]
        if "/" in normalized:
            options.append(normalized.split("/", 1)[1])
        for option in options:
            path = _relative_file(root, option, required=False)
            if path is not None:
                return path
        if required:
            raise FileNotFoundError(f"Metadata image cannot be resolved under {root}: {value}")
        return None

    non_test_paths = set()
    for split_name in ("train", "val", "validation"):
        split_groups = content.get(split_name, {})
        if isinstance(split_groups, dict):
            for entries in split_groups.values():
                for item in entries:
                    path = resolve(item.get("img_path", ""), False)
                    if path is not None:
                        non_test_paths.add(path)
    samples = []
    for category, entries in groups.items():
        for item in entries:
            if "split" in item and str(item["split"]).lower() != "test":
                raise ValueError(f"Contradictory non-test record in {metadata}: {item['split']}")
            image = resolve(item["img_path"], True)
            if image in non_test_paths:
                raise ValueError(f"Image is present in both test and a non-test metadata split: {image}")
            relative_parts = {part.lower() for part in image.relative_to(root.resolve()).parts[:-1]}
            if relative_parts & {"train", "training", "val", "validation"}:
                raise ValueError(f"Metadata test image points into a non-test directory: {image}")
            mask_text = item.get("mask_path", "")
            mask = resolve(mask_text, bool(mask_text))
            label = item.get("anomaly")
            if label not in {None, 0, 1}:
                raise ValueError(f"Invalid binary label in {metadata}: {label}")
            samples.append(Sample(image, mask, label, category, root.name, "test"))
    return samples


def _cvc_segmentation(root: Path) -> list[Sample]:
    """Apply the explicit CVC-only paired-all exception after real test splits.

    Unlike upstream placeholder/alternating image labels, every CVC image label
    is derived from its actual annotation. An invalid explicit test partition
    must fail rather than silently fall back to the entire dataset.
    """
    if root.name.lower() not in CVC_PAIRED_DATASETS:
        raise ValueError("Paired-all CVC reader accepts only the explicit dataset whitelist")
    test_root = _child(root, "test")
    if test_root is not None:
        samples = _paired_test_segmentation(test_root, root.name, root.name, strict_names=True)
        if samples is None:
            samples = _test_layout(root)
    else:
        samples = _metadata(root)
    if samples is None:
        samples = _paired_test_segmentation(root, root.name, root.name, "all", strict_names=True)
    if samples is None:
        raise ValueError("CVC requires an explicit paired test partition or root images/masks")
    validated = []
    for sample in samples:
        if (sample.mask_path is None or
                sample.path.name.casefold() != sample.mask_path.name.casefold()):
            raise ValueError(f"CVC requires a same-name mask for every image: {sample.path}")
        if set(part.lower() for part in sample.path.relative_to(root).parts[:-1]) & MASK_DIRECTORIES:
            raise ValueError(f"CVC image path points into a mask directory: {sample.path}")
        with Image.open(sample.mask_path) as annotation:
            label = int(_binary_mask(np.asarray(annotation), sample.mask_path).any())
        validated.append(Sample(sample.path, sample.mask_path, label, sample.category, root.name, sample.split))
    return validated


def discover_datasets(data_root: str | Path) -> dict[str, list[Sample]]:
    """Discover every dataset directory, evaluating only its explicit test partition.

    Test folders, official test labels or ``meta.json['test']`` are required.
    Missing/malformed test partitions emit a warning and an empty sample list.
    Kvasir uses its entire paired images/masks directory, labeled ``all``.
    Only CVC-ColonDB/CVC-ClinicDB may additionally use strict paired ``all``
    images when no explicit test partition exists. Existing dataset readers and
    their populations remain unchanged; no other unsplit fallback is allowed.
    The source VisA split remains strict through :func:`visa_split` for training.
    """
    root = Path(data_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Data root does not exist: {root}")
    datasets: dict[str, list[Sample]] = {}
    for directory in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name.lower()):
        try:
            if directory.name.lower() == "visa":
                samples = visa_split(directory, "test")
            elif directory.name.lower() == "kvasir":
                samples = _paired_test_segmentation(directory, directory.name, directory.name, "all")
                if samples is None:
                    raise ValueError("Kvasir requires paired images/masks for the explicit all-images evaluation")
            elif directory.name.lower() in CVC_PAIRED_DATASETS:
                samples = _cvc_segmentation(directory)
            else:
                samples = None
                for adapter in (_dagm, _test_layout, _metadata):
                    samples = adapter(directory)
                    if samples is not None:
                        break
                if samples is None:
                    raise ValueError("No explicit test split found (requires a test directory, official test split, or meta.json['test']); unsplit/all data are not evaluated")
            if not samples:
                raise ValueError("Explicit test split contains no supported images")
            evaluation_split(samples, directory.name)
            if len({s.path for s in samples}) != len(samples):
                raise ValueError(f"Duplicated evaluation images in {directory}")
            datasets[directory.name] = samples
        except (OSError, ValueError, KeyError, TypeError) as error:
            warnings.warn(f"Skipping dataset {directory.name}: {error}", stacklevel=2)
            datasets[directory.name] = []
    return datasets


class ImageDataset(Dataset):
    """Resize RGB inputs and binary masks without turning absent masks into labels."""

    def __init__(self, samples: Sequence[Sample], image_size: int | tuple[int, int]):
        self.samples = list(samples)
        self.image_size = (image_size, image_size) if isinstance(image_size, int) else tuple(image_size)
        if len(self.image_size) != 2 or any(size <= 0 for size in self.image_size):
            raise ValueError("image_size must be a positive integer or (height, width)")
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int | bool]:
        sample = self.samples[index]
        size = (self.image_size[1], self.image_size[0])
        with Image.open(sample.path) as source:
            image = source.convert("RGB").resize(size, Image.Resampling.BICUBIC)
            array = np.array(image, dtype=np.float32, copy=True) / 255.0
        tensor = (torch.from_numpy(array).permute(2, 0, 1) - self.mean) / self.std
        mask = torch.zeros((1, *self.image_size), dtype=torch.float32)
        if sample.mask_path is not None:
            with Image.open(sample.mask_path) as source:
                annotation = source.resize(size, Image.Resampling.NEAREST)
                values = np.array(annotation, copy=True)
                mask[0] = torch.from_numpy(_binary_mask(values, sample.mask_path).astype(np.float32))
        return {
            "image": tensor,
            "mask": mask,
            "label": sample.label if sample.label is not None else -1,
            "pixel_valid": sample.pixel_valid,
            "index": index,
        }
