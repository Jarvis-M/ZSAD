"""Small generated fixtures to verify the entire pipeline, never benchmark results."""
from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
from PIL import Image

from .config import load_config
from .engine import train


def make_fixture(data_root):
    data_root = Path(data_root)
    generator = np.random.default_rng(123)
    rows = []
    for category in ("object_a", "object_b"):
        for split, count in (("train", 3), ("test", 2)):
            for label in (0, 1):
                for index in range(count):
                    image = generator.integers(80, 150, (32, 32, 3), dtype=np.uint8)
                    mask = np.zeros((32, 32), dtype=np.uint8)
                    if label:
                        image[:16, :16] = 255
                        mask[:16, :16] = 255
                    name = f"{split}_{label}_{index}.png"
                    relative = Path(category) / "images" / name
                    path = data_root / "VisA" / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(image).save(path)
                    mask_relative = Path(category) / "masks" / name
                    if label:
                        mask_path = data_root / "VisA" / mask_relative
                        mask_path.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(mask).save(mask_path)
                    rows.append([category, split, "anomaly" if label else "normal", relative.as_posix(), mask_relative.as_posix() if label else ""])
    directory = data_root / "VisA" / "split_csv"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "2cls_highshot.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["object", "split", "label", "image", "mask"])
        writer.writerows(rows)
    for label, folder in [(0, "good"), (1, "defect")]:
        path = data_root / "MockTarget" / "widget" / "test" / folder / "0.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        image = generator.integers(80, 150, (32, 32, 3), dtype=np.uint8)
        mask = np.zeros((32, 32), dtype=np.uint8)
        if label:
            image[:16, :16] = 255
            mask[:16, :16] = 255
            mask_path = data_root / "MockTarget" / "widget" / "ground_truth" / folder / "0_mask.png"
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask).save(mask_path)
        Image.fromarray(image).save(path)


def smoke(output):
    output = Path(output).resolve()
    data_root = output / "fixture_data"
    make_fixture(data_root)
    config = load_config(overrides={
        "data_root": str(data_root), "output_dir": str(output / "model"), "image_size": 32,
        "device": "cpu", "cpu_threads": 2,
        "backbone": {"arch": "tiny", "weights": "", "layers": [0, 1]},
        "model": {"post_seg_adapter_dim": 4, "image_adapter_dim": 4, "hidden_dim": 32, "projection_dim": 16, "dropout": 0., "context_dilations": [1, 2]},
        "training": {"epochs": 2, "batch_size": 4, "learning_rate": .002, "min_lr": .00002,
                     "augmentation": False, "contrastive_samples": 32},
        "memory": {"bank_size": 8, "patches_per_image": 4, "cache_per_category_per_label": 32,
                   "coreset_candidates_per_category": 32, "calibration_samples": 32},
        "evaluation": {"pixel_bins": 1024, "batch_size": 4, "ablations": True},
    })
    return train(config)
