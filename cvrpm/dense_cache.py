"""Source-only full-image and crop-view patch memories for dense CV-RPM v7/v8."""
from __future__ import annotations

import copy
from numbers import Integral

import torch
from torch.nn import functional as F
from tqdm import tqdm

from .descriptors import validate_descriptor_schema


@torch.no_grad()
def extract_dense_train_cache(model, samples, config, device):
    """Build bounded category/patch-label reservoirs, retaining source image IDs.

    Full images and their crops use exactly the same source image identity, so
    memory calibration excludes every view of a query's own image. Image-task
    memories remain separate and are not created by this function.
    """
    from . import engine as legacy
    from .crops import paired_random_crop

    samples = list(samples)
    if not samples or any(sample.split != "train" for sample in samples):
        raise ValueError("Dense memory construction accepts only source TRAIN samples")
    if any(sample.label not in (0, 1) or not sample.pixel_valid for sample in samples):
        raise ValueError("Dense source memories require binary labels and real anomaly masks")
    options = config["memory"]
    crop_views = options.get("crop_views", 1)
    if isinstance(crop_views, bool) or not isinstance(crop_views, Integral) or crop_views < 0:
        raise ValueError("memory.crop_views must be a nonnegative integer")
    generator = torch.Generator(device="cpu").manual_seed(config["seed"])
    crop_generator = torch.Generator(device="cpu").manual_seed(config["seed"] + 104729)
    categories = {category: index for index, category in enumerate(sorted({sample.category for sample in samples}))}
    reservoirs, tiny_positive_fallbacks = {}, 0
    source_views = 0
    evidence = bool(getattr(model, "evidence_adaptation", False))
    if evidence and not callable(getattr(model, "memory_descriptor_schema", None)):
        raise ValueError("Evidence memory requires model.memory_descriptor_schema('pixel')")
    descriptor_schema = copy.deepcopy(model.memory_descriptor_schema("pixel")) if evidence else None
    model.eval()
    device = torch.device(device)
    for batch in tqdm(legacy.loader(samples, config), desc="Source TRAIN dense memories"):
        images, masks = batch["image"], batch["mask"]
        views = [(images, masks)]
        for _ in range(crop_views):
            cropped_images, cropped_masks, _boxes = paired_random_crop(
                images, masks, ratio=config["training"].get("crop_ratio", .625), generator=crop_generator)
            views.append((cropped_images, cropped_masks))
        for view_images, view_masks in views:
            with legacy.autocast(config, device):
                output = model(view_images.to(device, non_blocking=True), task="embedding")
            embedding = output.get("memory_embedding" if evidence else "embedding")
            if (not isinstance(embedding, torch.Tensor) or embedding.ndim != 4 or len(embedding) != len(batch["index"])
                    or not embedding.is_floating_point() or not torch.isfinite(embedding).all()):
                key = "memory_embedding" if evidence else "embedding"
                raise ValueError(f"Dense source memory needs finite [B,D,H,W] {key}")
            if evidence:
                validate_descriptor_schema(descriptor_schema, embedding.shape[1])
                if "descriptor_schema" in output:
                    validate_descriptor_schema(output["descriptor_schema"], embedding.shape[1])
                    if output["descriptor_schema"] != descriptor_schema:
                        raise ValueError("Source cache/model descriptor_schema mismatch")
            embedding = embedding.detach().float().cpu()
            height, width = embedding.shape[-2:]
            coverage = F.adaptive_avg_pool2d(view_masks.float().cpu(), (height, width)).flatten(1)
            occupancy = F.adaptive_max_pool2d(view_masks.float().cpu(), (height, width)).flatten(1) > 0
            source_views += len(view_images)
            for j, index in enumerate(batch["index"].tolist()):
                sample = samples[index]
                normal = (coverage[j] <= options["normal_max_coverage"]) & ~occupancy[j]
                anomaly = coverage[j] >= options["anomaly_min_coverage"]
                if sample.label == 1 and not anomaly.any() and occupancy[j].any():
                    anomaly[coverage[j].argmax()] = True
                    tiny_positive_fallbacks += 1
                features = embedding[j].flatten(1).T
                for label, eligible in ((0, normal), (1, anomaly)):
                    take = eligible.nonzero().flatten()
                    take = take[torch.randperm(len(take), generator=generator)[:options["patches_per_image"]]]
                    if not len(take):
                        continue
                    item = {
                        "embeddings": features[take].half(),
                        "labels": torch.full((len(take),), label, dtype=torch.long),
                        "image_ids": torch.full((len(take),), index, dtype=torch.long),
                        "categories": torch.full((len(take),), categories[sample.category], dtype=torch.long),
                        "priority": torch.rand(len(take), generator=generator),
                    }
                    key = (sample.category, label)
                    if key in reservoirs:
                        item = {name: torch.cat([reservoirs[key][name], value]) for name, value in item.items()}
                    cap = options["cache_per_category_per_label"]
                    if len(item["labels"]) > cap:
                        keep = item["priority"].topk(cap).indices
                        item = {name: value[keep] for name, value in item.items()}
                    reservoirs[key] = item
    if not reservoirs:
        raise ValueError("No usable source embeddings for dense memories")
    cache = {name: torch.cat([item[name] for item in reservoirs.values()])
             for name in next(iter(reservoirs.values())) if name != "priority"}
    if cache["labels"].unique().numel() != 2:
        raise ValueError("Dense source memories require both normal and real-anomaly patch embeddings")
    visa = all(sample.dataset.lower() == "visa" for sample in samples)
    cache["source"] = ("VisA 2cls_highshot TRAIN only" if visa else "Source TRAIN only") + f"; full images + {crop_views} paired crop views"
    cache["tiny_positive_fallbacks"] = tiny_positive_fallbacks
    cache["crop_views"] = int(crop_views)
    cache["source_image_count"] = len(samples)
    cache["source_views"] = source_views
    if evidence:
        cache["descriptor_schema"] = descriptor_schema
    return cache
