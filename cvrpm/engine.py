"""Single-stage task adaptation, source-only best selection and fixed evaluation."""
from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
import copy
import csv
import hashlib
import json
import logging
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
import yaml

from .config import resolve_config
from .data import ImageDataset, discover_datasets, evaluation_split, visa_split
from .memory import DualMemory
from .metrics import MetricAccumulator
from .model import CVRPM, pool_image_logits

LOG = logging.getLogger("cvrpm")
METRIC_NAMES = ("i_auroc", "i_ap", "p_auroc", "p_pro")
METRIC_COLUMNS = dict(zip(METRIC_NAMES, ("I-AUROC", "I-AP", "P-AUROC", "P-PRO")))
EVALUATION_PROTOCOL = "dataset_test_v2"
MODEL_VERSION = "cvrpm_v7"
SUPPORTED_MODEL_VERSIONS = {"cvrpm_v4", "cvrpm_v5", "cvrpm_v6", "cvrpm_v7", "cvrpm_v8"}


def model_version(config_or_model):
    """Identify the actual architecture, retaining adapter-disabled v4 models."""
    if isinstance(config_or_model, dict):
        if config_or_model.get("model", {}).get("evidence_adaptation", False):
            return "cvrpm_v8"
        if config_or_model.get("model", {}).get("dense_refinement", False):
            return "cvrpm_v7"
        if config_or_model.get("model", {}).get("task_decoupling", False):
            return "cvrpm_v6"
        enabled = config_or_model.get("backbone", {}).get("adapter", {}).get("enabled", False)
        return "cvrpm_v5" if enabled else "cvrpm_v4"
    version = getattr(config_or_model, "architecture_version", 4)
    if version not in (4, 5, 6, 7, 8):
        raise ValueError(f"Unsupported CV-RPM architecture version: {version}")
    return f"cvrpm_v{version}"


def build_optimizer(model, options):
    """Separate inserted encoder adapters from task heads without unfreezing DINO.

    Adapter-disabled models keep the original single parameter group and order,
    allowing old v4 AdamW states to resume without remapping optimizer tensors.
    """
    heads, adapters = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith(("encoder.task_adapters.", "image_adapters.", "seg_patch_adapters.")):
            adapters.append(parameter)
        elif name.startswith("encoder."):
            raise ValueError(f"Original DINOv3 base weights must remain frozen; found trainable {name}")
        else:
            heads.append(parameter)
    groups = []
    if heads:
        groups.append({"params": heads, "group_name": "task_heads", "lr": options["learning_rate"],
                       "initial_lr": options["learning_rate"], "min_lr": options["min_lr"]})
    if adapters:
        groups.append({"params": adapters, "group_name": "backbone_adapters",
                       "lr": options["adapter_learning_rate"], "initial_lr": options["adapter_learning_rate"],
                       "min_lr": options["adapter_min_lr"]})
    if not groups:
        raise ValueError("No trainable task heads or token adapters found")
    return torch.optim.AdamW(groups, lr=options["learning_rate"], weight_decay=options["weight_decay"])


def set_epoch_learning_rates(optimizer, options, epoch):
    """Apply independent head/adapter cosine schedules, including resume states."""
    fraction = .5 * (1 + math.cos(math.pi * epoch / max(options["epochs"] - 1, 1)))
    rates = {}
    for index, group in enumerate(optimizer.param_groups):
        # Older v4 optimizer snapshots do not have named groups. Their only
        # group still contains the task heads in the original parameter order.
        name = group.get("group_name", "task_heads" if index == 0 else "backbone_adapters")
        if name == "backbone_adapters":
            initial, minimum = options["adapter_learning_rate"], options["adapter_min_lr"]
        elif name == "task_heads":
            initial, minimum = options["learning_rate"], options["min_lr"]
        else:
            raise ValueError(f"Unknown optimizer parameter group: {name}")
        group.update(group_name=name, initial_lr=initial, min_lr=minimum,
                     lr=minimum + (initial - minimum) * fraction)
        rates[name] = group["lr"]
    return rates


def _check_model_identity(checkpoint, config):
    expected = model_version(config)
    if checkpoint["model_version"] != expected:
        raise ValueError(f"Checkpoint architecture {checkpoint['model_version']} differs from adapter configuration {expected}; "
                         "an old v4 checkpoint must keep token adapters disabled")


def setup(config):
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    torch.set_num_threads(config["cpu_threads"])
    name = config["device"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but this PyTorch environment has no usable CUDA device")
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    LOG.info("model=%s device=%s output=%s", model_version(config), device, output)
    return device, output


def autocast(config, device):
    if config["training"]["amp"] and device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.autocast("cuda", dtype=dtype)
    return nullcontext()


def sampling_weights(samples):
    """Equal source-category/label mass, despite VisA's roughly 8:1 image ratio."""
    counts = Counter((sample.category, sample.label) for sample in samples)
    return torch.tensor([1. / counts[(sample.category, sample.label)] for sample in samples], dtype=torch.double)


def loader(samples, config, training=False, epoch=0):
    generator = torch.Generator().manual_seed(config["seed"] + epoch)
    sampler = None
    if training and config["training"]["balanced_sampling"]:
        sampler = WeightedRandomSampler(sampling_weights(samples), len(samples), replacement=True, generator=generator)
    use_cuda = torch.cuda.is_available() if config["device"] == "auto" else config["device"].startswith("cuda")
    return DataLoader(ImageDataset(samples, config["image_size"]),
                      batch_size=config["training" if training else "evaluation"]["batch_size"],
                      shuffle=training and sampler is None, sampler=sampler, generator=generator,
                      num_workers=config["num_workers"], pin_memory=use_cuda,
                      persistent_workers=config["num_workers"] > 0)


def augment_pair(images, masks):
    """Apply the same random source-domain flips to images and real masks."""
    images, masks = images.clone(), masks.clone()
    for axis in (-1, -2):
        selected = torch.rand(len(images), device=images.device) < .5
        images[selected] = images[selected].flip(axis)
        masks[selected] = masks[selected].flip(axis)
    return images, masks


def bounded_score(logits):
    """Fixed monotonic ranking scale; avoids hard clipping and sigmoid ties at large logits."""
    return .5 + torch.atan(logits.float()) / math.pi


def _save_json(path, value):
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)


def atomic_save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format_version") != 2 or checkpoint.get("model_version") not in SUPPORTED_MODEL_VERSIONS:
        raise ValueError("This is not a supported CV-RPM v4/v5 checkpoint. Old two-stage weights cannot resume the single-stage architecture; start a new run.")
    return checkpoint


def _rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _checkpoint(model, config, epoch, optimizer, scaler, **extra):
    return {"format_version": 2, "model_version": model_version(model), "config": copy.deepcopy(config),
            "selection_protocol": EVALUATION_PROTOCOL,
            "heads": model.head_state_dict(), "stage": "joint", "epoch": epoch, "selected_epoch": epoch + 1,
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "rng": _rng_state(),
            "scheduler": {"type": "cosine", "completed_epochs": epoch + 1, "total_epochs": config["training"]["epochs"],
                          "groups": [{"name": group.get("group_name", "task_heads"),
                                      "learning_rate": group["lr"],
                                      "initial_lr": group.get("initial_lr", config["training"]["learning_rate"]),
                                      "min_lr": group.get("min_lr", config["training"]["min_lr"])}
                                     for group in optimizer.param_groups]},
            **extra}


def _source_samples(config):
    samples = visa_split(Path(config["data_root"]), "train")
    validation = visa_split(Path(config["data_root"]), "test")
    if {s.path.resolve() for s in samples} & {s.path.resolve() for s in validation}:
        raise ValueError("VisA TRAIN/TEST overlap detected")
    if not all(s.label in (0, 1) and s.pixel_valid for s in samples):
        raise ValueError("Source joint supervision requires all TRAIN image labels and anomaly masks")
    if {s.label for s in samples} != {0, 1}:
        raise ValueError("VisA highshot TRAIN must contain both normal and real anomalous images")
    return samples, validation


def _source_signature(samples):
    digest = hashlib.sha256()
    for sample in samples:
        digest.update(f"{sample.path}:{sample.mask_path}:{sample.category}:{sample.label}".encode())
        for path in (sample.path, sample.mask_path):
            if path is not None:
                stat = path.stat()
                digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


@torch.no_grad()
def extract_train_cache(model, samples, config, device):
    """Refresh source TRAIN embeddings in the current learned feature space, without gradients."""
    if getattr(model, "dense_refinement", False):
        from .dense_cache import extract_dense_train_cache
        return extract_dense_train_cache(model, samples, config, device)
    model.eval()
    options = config["memory"]
    generator = torch.Generator().manual_seed(config["seed"])
    categories = {cat: i for i, cat in enumerate(sorted({s.category for s in samples}))}
    reservoirs = {}
    tiny_positive_fallbacks = 0
    for batch in tqdm(loader(samples, config), desc="Source TRAIN memories"):
        with autocast(config, device):
            images = batch["image"].to(device)
            embedding = (model(images, task="embedding") if getattr(model, "task_decoupling", False)
                         else model(images))["embedding"].float()
        height, width = embedding.shape[-2:]
        coverage = F.adaptive_avg_pool2d(batch["mask"].float(), (height, width)).flatten(1)
        occupancy = F.adaptive_max_pool2d(batch["mask"].float(), (height, width)).flatten(1) > 0
        for j, index in enumerate(batch["index"].tolist()):
            sample = samples[index]
            normal = (coverage[j] <= options["normal_max_coverage"]) & ~occupancy[j]
            anomaly = coverage[j] >= options["anomaly_min_coverage"]
            # Preserve small real lesions when none cover half a patch; never call such patches normal.
            if sample.label == 1 and not anomaly.any() and occupancy[j].any():
                anomaly[coverage[j].argmax()] = True
                tiny_positive_fallbacks += 1
            features = embedding[j].flatten(1).T.cpu()
            for label, eligible in ((0, normal), (1, anomaly)):
                indexes = eligible.nonzero().flatten()
                indexes = indexes[torch.randperm(len(indexes), generator=generator)[:options["patches_per_image"]]]
                if not len(indexes):
                    continue
                item = {"embeddings": features[indexes].half(),
                        "labels": torch.full((len(indexes),), label, dtype=torch.long),
                        "image_ids": torch.full((len(indexes),), index, dtype=torch.long),
                        "categories": torch.full((len(indexes),), categories[sample.category], dtype=torch.long),
                        "priority": torch.rand(len(indexes), generator=generator)}
                key = (sample.category, label)
                if key in reservoirs:
                    item = {key_: torch.cat([reservoirs[key][key_], value]) for key_, value in item.items()}
                if len(item["labels"]) > options["cache_per_category_per_label"]:
                    keep = item["priority"].topk(options["cache_per_category_per_label"]).indices
                    item = {key_: value[keep] for key_, value in item.items()}
                reservoirs[key] = item
    if not reservoirs:
        raise ValueError("No usable source embeddings for final memories")
    cache = {key: torch.cat([item[key] for item in reservoirs.values()]) for key in next(iter(reservoirs.values())) if key != "priority"}
    if cache["labels"].unique().numel() != 2:
        raise ValueError("Both normal and real-anomaly source embeddings are required for dual memories")
    cache["source"] = "VisA 2cls_highshot TRAIN only"
    cache["tiny_positive_fallbacks"] = tiny_positive_fallbacks
    return cache


@torch.no_grad()
def evaluate_samples(model, memory, samples, config, device, dataset, save_dir=None, fusion=None):
    if getattr(model, "task_decoupling", False):
        from .decoupled_engine import evaluate_samples as evaluate_decoupled_samples
        return evaluate_decoupled_samples(model, memory, samples, config, device, dataset, save_dir, fusion)
    split = evaluation_split(samples, dataset)
    model.eval()
    options = config["evaluation"]
    fusion = fusion or options["fusion"]
    if fusion != "head" and memory is None:
        raise ValueError("Memory/hybrid evaluation needs a finalized TRAIN-only memory")
    # Every test image in the dataset feeds ONE accumulator. Categories are
    # only path/annotation metadata, never independent evaluation populations.
    accumulator = MetricAccumulator(options["pixel_bins"], options["max_fpr"])
    logit_sum, logit_sq, logit_count, saturated, score_count = 0., 0., 0, 0, 0
    logit_min, logit_max, correction_sum = float("inf"), -float("inf"), 0.
    for batch in tqdm(loader(samples, config), desc=f"Evaluate {dataset} ({fusion})"):
        with autocast(config, device):
            result = model(batch["image"].to(device))
        logits = result["logits"].float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"Non-finite logits for {dataset}")
        if fusion == "head":
            dense_logits = F.interpolate(logits, (config["image_size"], config["image_size"]), mode="bilinear", align_corners=False)
            maps = bounded_score(dense_logits).cpu()
            image_scores = bounded_score(pool_image_logits(logits, options["topk_fraction"])).cpu()
        else:
            scores, coverage = memory.score(result["embedding"], bounded_score(logits), fusion, options["blend"])
            maps = F.interpolate(scores, (config["image_size"], config["image_size"]), mode="bilinear", align_corners=False).float().cpu()
            k = max(1, math.ceil(scores.shape[-2] * scores.shape[-1] * options["topk_fraction"]))
            image_scores = scores.flatten(1).topk(k, dim=-1).values.mean(-1).cpu()
            correction_sum += float((scores - bounded_score(logits)).abs().sum())
        accumulator.update(image_scores, batch["label"], maps, batch["mask"], batch["pixel_valid"])
        for j, index in enumerate(batch["index"].tolist()):
            sample = samples[index]
            if save_dir is not None and options["save_maps"]:
                directory = Path(save_dir) / dataset
                directory.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(directory / f"{index:06d}_{sample.path.stem}.npz", score=maps[j, 0].numpy(),
                                    image_score=float(image_scores[j]), image_path=str(sample.path))
        logit_sum += float(logits.sum())
        logit_sq += float(logits.square().sum())
        logit_count += logits.numel()
        logit_min = min(logit_min, float(logits.min()))
        logit_max = max(logit_max, float(logits.max()))
        saturated += int(((maps <= 1e-6) | (maps >= 1 - 1e-6)).sum())
        score_count += maps.numel()
    mean = logit_sum / max(logit_count, 1)
    return {"dataset": dataset, "split": split, "status": "ok", "fusion": fusion,
            "model_version": model_version(model), "evaluation_protocol": EVALUATION_PROTOCOL,
            "metrics": accumulator.compute(), "images": len(samples),
            "score_diagnostics": {"logit_min": logit_min if logit_count else None, "logit_max": logit_max if logit_count else None,
                                  "logit_mean": mean, "logit_std": math.sqrt(max(logit_sq / max(logit_count, 1) - mean * mean, 0)),
                                  "saturated_pixel_fraction": saturated / max(score_count, 1),
                                  "memory_correction_mean": correction_sum / max(logit_count, 1)},
            "role": "source_model_selection" if dataset.lower() == "visa" else "external_zero_shot"}


def _write_results(output, results, filename="metrics"):
    _save_json(output / f"{filename}.json", results)
    rows = []
    for name, result in results.items():
        row = {"dataset": name, "split": result.get("split", "test"), "images": result.get("images", 0)}
        if "error" in result:
            row["note"] = result["error"]
        else:
            metrics = result["metrics"]
            row.update({column: metrics.get(key) for key, column in METRIC_COLUMNS.items()})
            notes = {**metrics.get("skipped", {}), **metrics.get("metric_notes", {})}
            notes = {METRIC_COLUMNS.get(key, key): value for key, value in notes.items()}
            row["note"] = json.dumps(notes, ensure_ascii=False)
        rows.append(row)
    with (output / f"{filename}.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "split", *METRIC_COLUMNS.values(), "images", "note"])
        writer.writeheader()
        writer.writerows(rows)


def evaluate_all(model, memory, config, device, output):
    datasets = discover_datasets(Path(config["data_root"]))
    modes = [config["evaluation"]["fusion"]]
    if config["evaluation"]["ablations"]:
        modes += [mode for mode in ("head", "memory", "hybrid") if mode not in modes]
    primary = None
    for mode in modes:
        results = {}
        for name, samples in datasets.items():
            try:
                if not samples:
                    raise ValueError("No usable test partition found (Kvasir alone allows all paired images)")
                results[name] = evaluate_samples(model, memory, samples, config, device, name, output / "maps" if mode == modes[0] else None, mode)
            except (OSError, ValueError) as error:
                LOG.exception("Dataset %s failed in %s: %s", name, mode, error)
                results[name] = {"dataset": name, "split": "all" if name.lower() == "kvasir" else "test", "status": "skipped" if not samples else "error",
                                 "images": len(samples), "error": str(error)}
            _write_results(output, results, "metrics" if mode == modes[0] else f"metrics_{mode}")
        if primary is None:
            primary = results
    return primary


def train(config, resume=None, skip_test=False):
    config = resolve_config(config)
    if config["model"].get("task_decoupling", False):
        from .decoupled_engine import train_decoupled
        return train_decoupled(config, resume, skip_test)
    device, output = setup(config)
    selection_fusion = config["evaluation"]["fusion"]
    if resume is None and any((output / name).exists() for name in ("best.pt", "last.pt", "last_projection.pt", "last_reconstruction.pt")):
        raise FileExistsError(f"Checkpoints already exist in {output}; use --resume or a new --output")
    source, validation = _source_samples(config)
    signature = _source_signature(source)
    validation_signature = _source_signature(validation)
    checkpoint = load_checkpoint(resume) if resume else None
    if checkpoint:
        previous = resolve_config(checkpoint["config"])
        _check_model_identity(checkpoint, config)
        if checkpoint.get("selection_protocol") != EVALUATION_PROTOCOL:
            raise ValueError("Resume evaluation protocol differs: old category-macro best scores cannot be mixed with dataset-level test scores; evaluate the old weights separately or start a new run")
        for key in ("backbone", "model", "image_size", "seed", "memory"):
            if previous[key] != config[key]:
                raise ValueError(f"Resume configuration differs in {key}")
        if checkpoint.get("source_signature") != signature:
            raise ValueError("VisA TRAIN source files/labels changed since the checkpoint")
        if checkpoint.get("validation_signature") != validation_signature:
            raise ValueError("VisA source validation files/labels changed since the checkpoint")
        for key, value in config["training"].items():
            if key not in ("epochs", "batch_size") and previous["training"][key] != value:
                raise ValueError(f"Resume training configuration differs in {key}")
        for key in ("fusion", "topk_fraction", "blend", "pixel_bins", "max_fpr"):
            if previous["evaluation"][key] != config["evaluation"][key]:
                raise ValueError(f"Resume evaluation {key} differs; best scores from different selection protocols cannot be mixed")
    model = CVRPM(config).to(device)
    if model_version(model) != model_version(config):
        raise ValueError("Constructed encoder token adapters do not match the configured model version")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    options = config["training"]
    optimizer = build_optimizer(model, options)
    scaler = torch.amp.GradScaler(device.type, enabled=options["amp"] and device.type == "cuda" and not torch.cuda.is_bf16_supported())
    history, best, start = [], -float("inf"), 0
    if checkpoint:
        model.load_head_state_dict(checkpoint["heads"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        _restore_rng(checkpoint["rng"])
        history = checkpoint["history"]
        best = checkpoint["best_score"]
        start = checkpoint["epoch"] + 1
        if checkpoint["stage"] == "final":
            # A finalized best contains complete history, but resumes optimizer at its selected epoch.
            history = [row for row in history if row["epoch"] <= start]
        if not (output / "best.pt").exists():
            snapshot = checkpoint.get("best_snapshot", checkpoint)
            snapshot = {key: value for key, value in snapshot.items() if key != "best_snapshot"}
            atomic_save(output / "best.pt", snapshot)
    with (output / "config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
    adapter_count = sum(parameter.numel() for name, parameter in model.named_parameters()
                        if parameter.requires_grad and name.startswith("encoder.task_adapters."))
    head_count = sum(parameter.numel() for parameter in parameters) - adapter_count
    LOG.info("One stage: %d epochs; source TRAIN=%d source validation=%d; selection=%s; "
             "original DINOv3 base frozen; trainable task heads=%d token adapters=%d",
             options["epochs"], len(source), len(validation), selection_fusion, head_count, adapter_count)
    for epoch in range(start, options["epochs"]):
        rates = set_epoch_learning_rates(optimizer, options, epoch)
        lr = rates.get("task_heads", rates.get("backbone_adapters"))
        model.train()
        totals, count, gradient_sum, steps = {}, 0, 0., 0
        for batch in tqdm(loader(source, config, training=True, epoch=epoch), desc=f"Joint epoch {epoch + 1}/{options['epochs']}"):
            images, masks = batch["image"].to(device, non_blocking=True), batch["mask"].to(device, non_blocking=True)
            if options["augmentation"]:
                images, masks = augment_pair(images, masks)
            optimizer.zero_grad(set_to_none=True)
            with autocast(config, device):
                losses = model.loss(images, masks, batch["label"].to(device), image_ids=batch["index"].to(device))
            if any(not torch.isfinite(value).all() for value in losses.values()):
                raise FloatingPointError("Non-finite joint training loss")
            scaler.scale(losses["loss"]).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(parameters, options["grad_clip"], error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.) + float(value.detach()) * len(images)
            gradient_sum += float(norm)
            count += len(images)
            steps += 1
        # The feature space changes during joint training. Refresh only TRAIN
        # memories, then select weights using the same retrieval path as testing.
        epoch_memory, memory_fields = None, {}
        if selection_fusion != "head":
            cache = extract_train_cache(model, source, config, device)
            epoch_memory = DualMemory.build(model, cache, config["memory"], device, config["seed"])
            memory_fields = {"memory": epoch_memory.state, "memory_epoch": epoch + 1,
                             "memory_tiny_positive_fallbacks": cache["tiny_positive_fallbacks"]}
            del cache
        metrics = evaluate_samples(model, epoch_memory, validation, config, device, "VisA", fusion=selection_fusion)
        values = [metrics["metrics"][key] for key in ("i_auroc", "p_auroc")]
        if any(value is None for value in values):
            raise ValueError("Source validation requires both Image and Pixel AUROC")
        score = float(np.mean(values))
        history.append({"stage": "joint", "epoch": epoch + 1, "learning_rate": lr, "learning_rates": rates,
                        **{key: value / max(count, 1) for key, value in totals.items()},
                        "gradient_norm": gradient_sum / max(steps, 1), "selection_score": score, "validation": metrics})
        LOG.info("epoch=%d loss=%.5f source_selection=%.6f best=%.6f learning_rates=%s",
                 epoch + 1, history[-1]["loss"], score, max(best, score), rates)
        if score > best:
            best = score
            atomic_save(output / "best.pt", _checkpoint(model, config, epoch, optimizer, scaler,
                        best_score=best, selection_score=score, source_signature=signature,
                        validation_signature=validation_signature, selection_fusion=selection_fusion,
                        history=history, **memory_fields))
        snapshot = load_checkpoint(output / "best.pt")
        snapshot = {key: value for key, value in snapshot.items() if key != "best_snapshot"}
        atomic_save(output / "last.pt", _checkpoint(model, config, epoch, optimizer, scaler,
                    best_score=best, best_snapshot=snapshot, source_signature=signature,
                    validation_signature=validation_signature, selection_fusion=selection_fusion, history=history))
        _save_json(output / "history.json", history)
    selected = load_checkpoint(output / "best.pt")
    model.load_head_state_dict(selected["heads"])
    model.eval()
    LOG.info("Best epoch=%d score=%.6f; loading its matching source memories", selected["selected_epoch"], selected["best_score"])
    if "memory" in selected:
        memory = DualMemory(selected["memory"], device)
        tiny_positive_fallbacks = selected.get("memory_tiny_positive_fallbacks", 0)
    else:
        # Explicit head-only comparison runs still export a source memory for
        # later ablations; this does not change their recorded selection rule.
        cache = extract_train_cache(model, source, config, device)
        memory = DualMemory.build(model, cache, config["memory"], device, config["seed"])
        tiny_positive_fallbacks = cache["tiny_positive_fallbacks"]
    final = {**selected, "config": config, "stage": "final", "memory": memory.state, "history": history,
             "completed_epochs": max((row["epoch"] for row in history), default=0),
             "memory_epoch": selected["selected_epoch"], "selection_fusion": selection_fusion,
             "memory_tiny_positive_fallbacks": tiny_positive_fallbacks,
             "protocol": "Single-stage; TRAIN-only memories; whole VisA TEST selects matching weights and memories; dataset-level test-only evaluation"}
    atomic_save(output / "best.pt", final)
    _save_json(output / "history.json", history)
    _save_json(output / "training_summary.json", {"model_version": model_version(model), "epochs": final["completed_epochs"],
               "selected_epoch": final["selected_epoch"], "selection_score": final["selection_score"],
               "selection_protocol": EVALUATION_PROTOCOL,
               "selection_rule": "mean(I-AUROC, P-AUROC) on all VisA TEST images combined; no category averaging",
               "memory_source": memory.state["source"], "memory_epoch": final["memory_epoch"],
               "selection_fusion": selection_fusion, "fusion": config["evaluation"]["fusion"],
               "base_encoder_frozen": True, "trainable_head_parameters": head_count,
               "trainable_token_adapter_parameters": adapter_count})
    if not skip_test:
        evaluate_all(model, memory, config, device, output)
    return output / "best.pt"


def evaluate_checkpoint(path, overrides=None):
    checkpoint = load_checkpoint(path)
    if checkpoint["model_version"] in ("cvrpm_v6", "cvrpm_v7", "cvrpm_v8"):
        from .decoupled_engine import evaluate_decoupled_checkpoint
        return evaluate_decoupled_checkpoint(checkpoint, path, overrides)
    config = copy.deepcopy(checkpoint["config"])
    # Retrieval is the default even for older v4 checkpoints that recorded a
    # head-only default. An explicit override remains available for comparisons.
    config["evaluation"]["fusion"] = "memory"
    for key, value in (overrides or {}).items():
        if key in ("evaluation", "backbone"):
            config[key].update(value)
        else:
            config[key] = value
    config = resolve_config(config)
    _check_model_identity(checkpoint, config)
    if config["evaluation"]["fusion"] != "head" and "memory" not in checkpoint:
        raise ValueError("Dual-memory retrieval needs matching source TRAIN memories in the checkpoint; finish training/building memories first")
    device, output = setup(config)
    with (output / "evaluation_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump({"checkpoint": str(Path(path).resolve()), **config}, handle, sort_keys=False, allow_unicode=True)
    _save_json(output / "evaluation_provenance.json", {
        "checkpoint": str(Path(path).resolve()), "selected_epoch": checkpoint["selected_epoch"],
        "selection_fusion": checkpoint.get("selection_fusion", checkpoint["config"]["evaluation"]["fusion"]),
        "evaluation_fusion": config["evaluation"]["fusion"],
        "selection_protocol": checkpoint.get("selection_protocol", "category_macro_v1"),
        "evaluation_protocol": EVALUATION_PROTOCOL,
        "split": "test_with_kvasir_all_and_cvc_paired_fallback", "aggregation": "dataset",
        "model_version": checkpoint["model_version"],
    })
    model = CVRPM(config).to(device)
    if model_version(model) != checkpoint["model_version"]:
        raise ValueError("Constructed task adapters do not match the checkpoint model version")
    model.load_head_state_dict(checkpoint["heads"])
    memory = DualMemory(checkpoint["memory"], device) if "memory" in checkpoint else None
    return evaluate_all(model, memory, config, device, output)
