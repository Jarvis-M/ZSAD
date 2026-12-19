"""Independent source selection and schema-safe memories for CV-RPM v6-v8.

Both tasks are optimized in one loop. Their trainable parameters are disjoint,
so source-selected image and segmentation snapshots can be combined, together
with the source memory built from each snapshot's own feature space.
"""
from __future__ import annotations

import copy
import logging
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm
import yaml

from . import engine as legacy
from .config import resolve_config
from .data import discover_datasets, evaluation_split
from .descriptors import validate_descriptor_schema
from .memory import DualMemory
from .metrics import MetricAccumulator


LOG = logging.getLogger("cvrpm")
VERSION = "cvrpm_v6"
SUPPORTED_VERSIONS = {"cvrpm_v6", "cvrpm_v7", "cvrpm_v8"}
TASKS = ("classification", "segmentation")


def _image_fusion_label(fusion):
    return "head" if fusion == "head" else f"independent_image_{fusion}"


def _validate_v6(checkpoint, role=None):
    if checkpoint.get("format_version") != 2 or checkpoint.get("model_version") not in SUPPORTED_VERSIONS:
        raise ValueError("Decoupled training/evaluation requires a CV-RPM v6/v7/v8 checkpoint")
    if role is not None and checkpoint.get("checkpoint_role") != role:
        raise ValueError(f"Expected a v6/v7/v8 {role} checkpoint")


def _is_dense(config_or_model):
    return legacy.model_version(config_or_model) in {"cvrpm_v7", "cvrpm_v8"}


def _model_schema(model, task):
    if legacy.model_version(model) != "cvrpm_v8":
        return None
    schema = copy.deepcopy(model.memory_descriptor_schema(task))
    validate_descriptor_schema(schema, schema.get("feature_dim") if isinstance(schema, dict) else 0)
    return schema


def _check_schema(observed, expected, description, feature_dim=None):
    if expected is None:
        return
    if observed is None:
        raise ValueError(f"Missing {description} descriptor_schema for a v8 feature space")
    validate_descriptor_schema(observed, expected["feature_dim"] if feature_dim is None else feature_dim)
    if observed != expected:
        raise ValueError(f"{description} descriptor_schema mismatch: feature-space semantics differ")


def _validate_memory_schemas(model, memories):
    if legacy.model_version(model) != "cvrpm_v8" or memories is None:
        return
    if not isinstance(memories, dict) or set(memories) != {"pixel", "image"}:
        raise ValueError("v8 schema validation requires both pixel and image memories")
    for task in ("pixel", "image"):
        memories[task].validate_query_schema(_model_schema(model, task))


def _crop_generator(config, epoch):
    """An epoch-local CPU stream, independent of all global model RNGs."""
    return torch.Generator(device="cpu").manual_seed((config["seed"] + 1000003 * (epoch + 1)) % (2 ** 63))


def _add_crop_loss(model, losses, images, masks, image_ids, config, device, generator):
    """Add segmentation-only crop supervision without advancing model RNGs."""
    if not _is_dense(config):
        return losses
    result = dict(losses)
    weight = config["training"]["loss_crop"]
    if weight == 0:
        result["crop_loss"] = losses["segmentation_loss"].detach() * 0
        return result
    from .crops import paired_random_crop
    cropped_images, cropped_masks, _ = paired_random_crop(
        images, masks, ratio=config["training"]["crop_ratio"], generator=generator)
    device = torch.device(device)
    devices = ([device.index if device.index is not None else torch.cuda.current_device()]
               if device.type == "cuda" else [])
    # CPU and this device's CUDA RNG are restored on exit. Additional crop
    # dropout cannot change the next global augmentation/classification pass.
    with torch.random.fork_rng(devices=devices):
        with legacy.autocast(config, device):
            crop_losses = model.segmentation_loss(cropped_images, cropped_masks, image_ids=image_ids)
        if any(not torch.isfinite(value).all() for value in crop_losses.values()):
            raise FloatingPointError("Non-finite dense crop segmentation loss")
        crop_loss = crop_losses["segmentation_loss"]
    result["crop_loss"] = crop_loss
    result["segmentation_loss"] = losses["segmentation_loss"] + weight * crop_loss
    result["loss"] = losses["loss"] + weight * crop_loss
    return result


def _segmentation_selection(metrics, config_or_model):
    names = ("p_auroc", "p_pro") if _is_dense(config_or_model) else ("p_auroc",)
    values = {name: metrics.get(name) for name in names}
    if any(value is None or not math.isfinite(value) for value in values.values()):
        raise ValueError("Source segmentation selection requires " + " and ".join(names))
    metric = "mean(p_auroc,p_pro)" if len(names) == 2 else "p_auroc"
    return float(np.mean(list(values.values()))), metric, values


def _tile_protocol(config):
    if not _is_dense(config):
        return None
    options = config["evaluation"]
    return {"tile_inference": options["tile_inference"], "tile_ratio": options["tile_ratio"],
            "tile_blend": options["tile_blend"], "pixel_canvas": [config["image_size"], config["image_size"]],
            "classification_uses_tiles": False}


def _selection_rule(config):
    segmentation = "mean(P-AUROC,P-PRO)" if _is_dense(config) else "P-AUROC"
    return f"independent classification I-AUROC and segmentation {segmentation} on complete VisA TEST"


def _merge_tasks(classification, segmentation):
    overlap = set(classification) & set(segmentation)
    if overlap:
        raise ValueError(f"Decoupled task state dictionaries overlap: {sorted(overlap)}")
    return {**classification, **segmentation}


@torch.no_grad()
def extract_image_cache(model, samples, config, device):
    """One global descriptor per source image, with category/label reservoirs."""
    device = torch.device(device)
    model.eval()
    options = config["memory"]
    generator = torch.Generator().manual_seed(config["seed"])
    categories = {cat: i for i, cat in enumerate(sorted({sample.category for sample in samples}))}
    cap = options["cache_per_category_per_label"]
    descriptor_schema = _model_schema(model, "image")
    reservoirs = {}
    for batch in tqdm(legacy.loader(samples, config), desc="Source TRAIN image memory"):
        with legacy.autocast(config, device):
            output = model(batch["image"].to(device), task="classification")
        features = output["image_embedding"].detach().float().cpu()
        if features.ndim != 2 or len(features) != len(batch["index"]) or not torch.isfinite(features).all():
            raise ValueError("Image memory requires finite [B,D] image embeddings")
        _check_schema(output.get("image_descriptor_schema"), descriptor_schema, "Source image output", features.shape[1])
        for j, index in enumerate(batch["index"].tolist()):
            sample = samples[index]
            if sample.label not in (0, 1):
                raise ValueError("Source image-memory labels must be binary")
            item = {
                "embeddings": features[j:j + 1].half(),
                "labels": torch.tensor([sample.label], dtype=torch.long),
                "image_ids": torch.tensor([index], dtype=torch.long),
                "categories": torch.tensor([categories[sample.category]], dtype=torch.long),
                "priority": torch.rand(1, generator=generator),
            }
            key = (sample.category, sample.label)
            if key in reservoirs:
                item = {name: torch.cat([reservoirs[key][name], value]) for name, value in item.items()}
            if len(item["labels"]) > cap:
                take = item["priority"].topk(cap).indices
                item = {name: value[take] for name, value in item.items()}
            reservoirs[key] = item
    if not reservoirs:
        raise ValueError("No source image embeddings found")
    cache = {name: torch.cat([item[name] for item in reservoirs.values()])
             for name in next(iter(reservoirs.values())) if name != "priority"}
    if cache["labels"].unique().numel() != 2:
        raise ValueError("Image memory requires normal and real-anomalous source images")
    cache["source"] = "VisA 2cls_highshot TRAIN only; one image embedding per source image"
    if descriptor_schema is not None:
        cache["descriptor_schema"] = descriptor_schema
    return cache


def _image_memory_options(config):
    options = copy.deepcopy(config["memory"])
    options["bank_size"] = options["image_bank_size"]
    return options


def _memory_diagnostics(memories):
    """Expose source support, including a legitimate all-head fallback."""
    result = {}
    for name, memory in memories.items():
        state = memory.state
        calibration = state["calibration"]
        result[name] = {
            "strategy": state.get("strategy", "global"), "memory_version": state["memory_version"],
            "supported_categories": calibration.get("supported_categories"),
            "source_categories": calibration.get("category_count"),
            "calibration_samples": calibration["samples"],
            "normal_prototypes": len(state["normal"]), "anomaly_prototypes": len(state["anomaly"]),
        }
    return result


@torch.no_grad()
def build_memories(model, source, config, device):
    """Refresh both memories from TRAIN, never source validation or targets."""
    pixel_cache = legacy.extract_train_cache(model, source, config, device)
    _check_schema(pixel_cache.get("descriptor_schema"), _model_schema(model, "pixel"), "Source pixel cache",
                  pixel_cache["embeddings"].shape[1])
    pixel = DualMemory.build(model, pixel_cache, config["memory"], device, config["seed"])
    fields = {"tiny_positive_fallbacks": pixel_cache.get("tiny_positive_fallbacks", 0)}
    del pixel_cache
    image_cache = extract_image_cache(model, source, config, device)
    image = DualMemory.build(model, image_cache, _image_memory_options(config), device, config["seed"])
    del image_cache
    memories = {"pixel": pixel, "image": image}
    _validate_memory_schemas(model, memories)
    fields["memory_diagnostics"] = _memory_diagnostics(memories)
    LOG.info("Source-only memory support: %s", fields["memory_diagnostics"])
    return memories, fields


def _memory_bundle(state, device):
    if not isinstance(state, dict) or set(state) != {"pixel", "image"}:
        raise ValueError("A combined decoupled checkpoint needs independent pixel and image memories")
    return {name: DualMemory(value, device) for name, value in state.items()}


@torch.no_grad()
def evaluate_samples(model, memories, samples, config, device, dataset, save_dir=None, fusion=None):
    """Independent image score and pixel map; image scores never pool seg maps."""
    device = torch.device(device)
    split = evaluation_split(samples, dataset)
    model.eval()
    options = config["evaluation"]
    fusion = fusion or options["fusion"]
    if fusion not in ("head", "memory", "hybrid"):
        raise ValueError("v6 fusion must be head, memory, or hybrid")
    if fusion != "head" and (not memories or set(memories) != {"pixel", "image"}):
        raise ValueError("v6 retrieval needs independent source image and pixel memories")
    _validate_memory_schemas(model, memories)
    image_schema, pixel_schema = _model_schema(model, "image"), _model_schema(model, "pixel")
    accumulator = MetricAccumulator(options["pixel_bins"], options["max_fpr"])
    image_sum, image_count = 0., 0
    image_coverage_sum, pixel_coverage_sum, pixel_count = 0., 0., 0
    for batch in tqdm(legacy.loader(samples, config), desc=f"Evaluate {dataset} (decoupled {fusion})"):
        images = batch["image"].to(device)
        with legacy.autocast(config, device):
            result = model(images)
        _check_schema(result.get("image_descriptor_schema"), image_schema, "Query image output",
                      result["image_embedding"].shape[1] if image_schema is not None else None)
        _check_schema(result.get("pixel_descriptor_schema"), pixel_schema, "Query pixel output")
        image_logits = result["image_logits"].float().reshape(-1)
        logits = result["logits"].float()
        if len(image_logits) != len(batch["image"]) or not torch.isfinite(image_logits).all() or not torch.isfinite(logits).all():
            raise FloatingPointError(f"Non-finite or invalid task logits for {dataset}")
        image_head = legacy.bounded_score(image_logits)
        if _is_dense(model):
            from .dense_inference import segment_with_tiles
            with legacy.autocast(config, device):
                maps, pixel_coverage = segment_with_tiles(model, images, memories["pixel"] if memories else None,
                                                         config, fusion, global_result=result)
            maps = maps.float().cpu()
            if fusion != "head":
                pixel_coverage_sum += float(pixel_coverage.sum())
                pixel_count += pixel_coverage.numel()
        elif fusion == "head":
            dense_logits = F.interpolate(logits, (config["image_size"], config["image_size"]),
                                         mode="bilinear", align_corners=False)
            maps = legacy.bounded_score(dense_logits).cpu()
        else:
            scores, pixel_coverage = memories["pixel"].score(result["embedding"], legacy.bounded_score(logits),
                                                            fusion=fusion, blend=options["blend"])
            maps = F.interpolate(scores, (config["image_size"], config["image_size"]),
                                 mode="bilinear", align_corners=False).float().cpu()
            pixel_coverage_sum += float(pixel_coverage.sum())
            pixel_count += pixel_coverage.numel()
        if fusion == "head":
            image_scores = image_head.cpu()
        else:
            # The classification stream's own global embedding and memory are
            # independent of all segmentation adapters, heads and pixel maps.
            image_embedding = result["image_embedding"].float()
            if image_embedding.ndim != 2 or len(image_embedding) != len(image_logits):
                raise ValueError("Expected independent [B,D] image embeddings")
            scored, image_coverage = memories["image"].score(image_embedding[:, :, None, None], image_head[:, None, None, None],
                                                            fusion=fusion, blend=options["image_memory_blend"])
            image_scores = scored.flatten().float().cpu()
            image_coverage_sum += float(image_coverage.sum())
        accumulator.update(image_scores, batch["label"], maps, batch["mask"], batch["pixel_valid"])
        for j, index in enumerate(batch["index"].tolist()):
            sample = samples[index]
            if save_dir is not None and options["save_maps"]:
                directory = Path(save_dir) / dataset
                directory.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(directory / f"{index:06d}_{sample.path.stem}.npz", score=maps[j, 0].numpy(),
                                    image_score=float(image_scores[j]), image_path=str(sample.path))
        image_sum += float(image_logits.sum())
        image_count += len(image_logits)
    return {"dataset": dataset, "split": split, "status": "ok", "fusion": fusion,
            "image_fusion": _image_fusion_label(fusion),
            "model_version": legacy.model_version(model), "evaluation_protocol": legacy.EVALUATION_PROTOCOL,
            **({"tile_protocol": _tile_protocol(config)} if _is_dense(config) else {}),
            "metrics": accumulator.compute(), "images": len(samples),
            "score_diagnostics": {"independent_image_logit_mean": image_sum / max(image_count, 1),
                                  "image_memory_coverage_mean": image_coverage_sum / max(image_count, 1) if fusion != "head" else None,
                                  "pixel_memory_coverage_mean": pixel_coverage_sum / max(pixel_count, 1) if fusion != "head" else None,
                                  "image_score_uses_segmentation_map": False},
            "role": "source_model_selection" if dataset.lower() == "visa" else "external_zero_shot"}


def evaluate_all(model, memories, config, device, output):
    datasets = discover_datasets(Path(config["data_root"]))
    # This filter applies only to final evaluation, never to source selection.
    if config["evaluation"].get("exclude_visa", False):
        datasets = {name: samples for name, samples in datasets.items() if name.casefold() != "visa"}
    modes = [config["evaluation"]["fusion"]]
    if config["evaluation"]["ablations"]:
        modes.extend(mode for mode in ("head", "memory", "hybrid") if mode not in modes)
    primary = None
    for mode in modes:
        results = {}
        for name, samples in datasets.items():
            try:
                if not samples:
                    raise ValueError("No usable evaluation partition found")
                results[name] = evaluate_samples(model, memories, samples, config, device, name,
                                                output / "maps" if mode == modes[0] else None, mode)
            except (OSError, ValueError) as error:
                LOG.exception("Dataset %s failed in decoupled %s: %s", name, mode, error)
                results[name] = {"dataset": name, "split": "all" if name.lower() == "kvasir" else "test",
                                 "status": "skipped" if not samples else "error", "images": len(samples), "error": str(error)}
            legacy._write_results(output, results, "metrics" if mode == modes[0] else f"metrics_{mode}")
        if primary is None:
            primary = results
    return primary


def _branch_snapshot(model, config, task, epoch, score, memory, signature, validation_signature, components=None):
    return {"format_version": 2, "model_version": legacy.model_version(model), "checkpoint_role": "branch_best",
            "stage": "branch_best", "task": task, "config": copy.deepcopy(config),
            "selection_protocol": legacy.EVALUATION_PROTOCOL, "selected_epoch": epoch + 1,
            "selection_metric": ("i_auroc" if task == "classification" else
                                 "mean(p_auroc,p_pro)" if _is_dense(model) else "p_auroc"),
            "selection_components": components or {"i_auroc" if task == "classification" else "p_auroc": score},
            "selection_score": score, "heads": model.task_state_dict(task), "memory": memory.state,
            "source_signature": signature, "validation_signature": validation_signature,
            "source_only": True, "image_epoch" if task == "classification" else "seg_epoch": epoch + 1}


def _validate_resume(checkpoint, config, signature, validation_signature):
    _validate_v6(checkpoint)
    if checkpoint["model_version"] != legacy.model_version(config):
        raise ValueError("Resume model version differs; cross-version training is not supported")
    if checkpoint.get("checkpoint_role") != "last" or checkpoint.get("stage") != "joint":
        raise ValueError("Resume accepts only last.pt. The combined best.pt contains parameters selected across epochs.")
    if checkpoint.get("selection_protocol") != legacy.EVALUATION_PROTOCOL:
        raise ValueError("Resume source evaluation protocol differs")
    previous = resolve_config(checkpoint["config"])
    for key in ("backbone", "model", "image_size", "seed", "memory"):
        if previous[key] != config[key]:
            raise ValueError(f"Resume configuration differs in {key}")
    for key, value in config["training"].items():
        if key not in ("epochs", "batch_size") and previous["training"][key] != value:
            raise ValueError(f"Resume training configuration differs in {key}")
    for key in ("fusion", "topk_fraction", "blend", "image_memory_blend", "pixel_bins", "max_fpr"):
        if previous["evaluation"][key] != config["evaluation"][key]:
            raise ValueError(f"Resume evaluation {key} differs")
    if _is_dense(config):
        for key in ("tile_inference", "tile_ratio", "tile_blend", "pixel_fusion"):
            if previous["evaluation"][key] != config["evaluation"][key]:
                raise ValueError(f"Resume evaluation {key} differs")
    if checkpoint.get("source_signature") != signature or checkpoint.get("validation_signature") != validation_signature:
        raise ValueError("Source TRAIN/validation files or labels changed since the checkpoint")
    for task, key in (("classification", "best_cls_snapshot"), ("segmentation", "best_seg_snapshot")):
        snapshot = checkpoint.get(key)
        if not isinstance(snapshot, dict) or snapshot.get("task") != task or snapshot.get("checkpoint_role") != "branch_best":
            raise ValueError(f"Resume checkpoint lacks its coherent {task} best snapshot")


def train_decoupled(config, resume=None, skip_test=False):
    config = resolve_config(config)
    device, output = legacy.setup(config)
    existing_names = ("best.pt", "best_cls.pt", "best_seg.pt", "last.pt", "last_projection.pt", "last_reconstruction.pt")
    if resume is None and any((output / name).exists() for name in existing_names):
        raise FileExistsError(f"Checkpoints already exist in {output}; use --resume or a new --output")
    source, validation = legacy._source_samples(config)
    signature, validation_signature = legacy._source_signature(source), legacy._source_signature(validation)
    checkpoint = legacy.load_checkpoint(resume) if resume else None
    if checkpoint:
        _validate_resume(checkpoint, config, signature, validation_signature)
    model = legacy.CVRPM(config).to(device)
    if getattr(model, "architecture_version", None) not in (6, 7, 8) or legacy.model_version(model) != legacy.model_version(config):
        raise ValueError("train_decoupled requires a matching v6/v7/v8 independent-task architecture")
    options = config["training"]
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    classification_names = set(model.task_state_dict("classification"))
    segmentation_names = set(model.task_state_dict("segmentation"))
    if classification_names & segmentation_names:
        raise ValueError("Independent training tasks must not share state")
    cls_parameters, seg_parameters = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name in classification_names:
            cls_parameters.append(parameter)
        elif name in segmentation_names:
            seg_parameters.append(parameter)
        else:
            raise ValueError(f"Trainable parameter is outside both task snapshots: {name}")
    if not cls_parameters or not seg_parameters:
        raise ValueError("Both independent tasks require trainable parameters")
    optimizer = legacy.build_optimizer(model, options)
    scaler = torch.amp.GradScaler(device.type, enabled=options["amp"] and device.type == "cuda" and not torch.cuda.is_bf16_supported())
    history, start = [], 0
    best_cls, best_seg = None, None
    if checkpoint:
        model.load_head_state_dict(checkpoint["heads"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        legacy._restore_rng(checkpoint["rng"])
        history, start = checkpoint["history"], checkpoint["epoch"] + 1
        best_cls, best_seg = checkpoint["best_cls_snapshot"], checkpoint["best_seg_snapshot"]
        legacy.atomic_save(output / "best_cls.pt", best_cls)
        legacy.atomic_save(output / "best_seg.pt", best_seg)
    with (output / "config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
    LOG.info("%s one-stage joint optimization; %s", legacy.model_version(model), _selection_rule(config))
    for epoch in range(start, options["epochs"]):
        rates = legacy.set_epoch_learning_rates(optimizer, options, epoch)
        crop_generator = _crop_generator(config, epoch) if _is_dense(config) else None
        model.train()
        totals, count, gradient_sum, cls_gradient_sum, seg_gradient_sum, steps = {}, 0, 0., 0., 0., 0
        for batch in tqdm(legacy.loader(source, config, training=True, epoch=epoch), desc=f"Decoupled epoch {epoch + 1}/{options['epochs']}"):
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            if options["augmentation"]:
                images, masks = legacy.augment_pair(images, masks)
            optimizer.zero_grad(set_to_none=True)
            with legacy.autocast(config, device):
                losses = model.loss(images, masks, batch["label"].to(device), image_ids=batch["index"].to(device))
            losses = _add_crop_loss(model, losses, images, masks, batch["index"].to(device),
                                    config, device, crop_generator)
            if any(not torch.isfinite(value).all() for value in losses.values()):
                raise FloatingPointError("Non-finite decoupled training loss")
            scaler.scale(losses["loss"]).backward()
            scaler.unscale_(optimizer)
            # A global clipping coefficient would couple otherwise disjoint
            # tasks: a large pixel gradient could shrink classification updates.
            cls_norm = torch.nn.utils.clip_grad_norm_(cls_parameters, options["grad_clip"], error_if_nonfinite=True)
            seg_norm = torch.nn.utils.clip_grad_norm_(seg_parameters, options["grad_clip"], error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.) + float(value.detach()) * len(images)
            count += len(images)
            cls_gradient_sum += float(cls_norm)
            seg_gradient_sum += float(seg_norm)
            gradient_sum += math.hypot(float(cls_norm), float(seg_norm))
            steps += 1
        memories, memory_fields = build_memories(model, source, config, device)
        metrics = evaluate_samples(model, memories, validation, config, device, "VisA")
        cls_score = metrics["metrics"]["i_auroc"]
        if cls_score is None or not math.isfinite(cls_score):
            raise ValueError("Independent source classification selection requires I-AUROC")
        cls_score = float(cls_score)
        seg_score, seg_metric, seg_components = _segmentation_selection(metrics["metrics"], model)
        history.append({"stage": "joint_decoupled", "epoch": epoch + 1, "learning_rates": rates,
                        **{key: value / max(count, 1) for key, value in totals.items()},
                        "gradient_norm": gradient_sum / max(steps, 1),
                        "classification_gradient_norm": cls_gradient_sum / max(steps, 1),
                        "segmentation_gradient_norm": seg_gradient_sum / max(steps, 1), "classification_selection_score": cls_score,
                        "segmentation_selection_score": seg_score,
                        "segmentation_selection_metric": seg_metric, "segmentation_selection_components": seg_components,
                        "validation": metrics})
        if best_cls is None or cls_score > best_cls["selection_score"]:
            best_cls = _branch_snapshot(model, config, "classification", epoch, cls_score, memories["image"], signature, validation_signature)
            legacy.atomic_save(output / "best_cls.pt", best_cls)
        if best_seg is None or seg_score > best_seg["selection_score"]:
            best_seg = _branch_snapshot(model, config, "segmentation", epoch, seg_score, memories["pixel"], signature, validation_signature,
                                        components=seg_components)
            legacy.atomic_save(output / "best_seg.pt", best_seg)
        last = {"format_version": 2, "model_version": legacy.model_version(model), "checkpoint_role": "last", "stage": "joint",
                "config": copy.deepcopy(config), "selection_protocol": legacy.EVALUATION_PROTOCOL,
                "epoch": epoch, "heads": model.head_state_dict(), "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(), "rng": legacy._rng_state(), "history": history,
                "source_signature": signature, "validation_signature": validation_signature,
                "best_cls_snapshot": best_cls, "best_seg_snapshot": best_seg,
                "scheduler": {"type": "cosine", "completed_epochs": epoch + 1, "total_epochs": options["epochs"], "learning_rates": rates},
                **({"crop_sampling": {"generator": "private CPU", "epoch_seed_formula": "(seed + 1000003 * (epoch + 1)) % 2**63",
                                       "crop_ratio": options["crop_ratio"], "loss_crop": options["loss_crop"]},
                    "tile_protocol": _tile_protocol(config)} if _is_dense(config) else {}),
                **memory_fields}
        legacy.atomic_save(output / "last.pt", last)
        legacy._save_json(output / "history.json", history)
        LOG.info("%s epoch=%d loss=%.6f source I-AUROC=%.6f segmentation=%s %.6f best_cls_epoch=%d best_seg_epoch=%d",
                 legacy.model_version(model), epoch + 1, history[-1]["loss"], cls_score, seg_metric, seg_score,
                 best_cls["selected_epoch"], best_seg["selected_epoch"])
    if best_cls is None or best_seg is None:
        raise ValueError("No complete source-selected classification and segmentation snapshots exist")
    model.load_task_state_dict(best_cls["heads"], "classification")
    model.load_task_state_dict(best_seg["heads"], "segmentation")
    selected_epochs = {"classification": best_cls["selected_epoch"], "segmentation": best_seg["selected_epoch"]}
    memories = _memory_bundle({"pixel": best_seg["memory"], "image": best_cls["memory"]}, device)
    _validate_memory_schemas(model, memories)
    final = {"format_version": 2, "model_version": legacy.model_version(model), "checkpoint_role": "combined_best", "stage": "final",
             "config": copy.deepcopy(config), "selection_protocol": legacy.EVALUATION_PROTOCOL,
             "heads": _merge_tasks(best_cls["heads"], best_seg["heads"]),
             "memory": {"pixel": best_seg["memory"], "image": best_cls["memory"]},
             "selected_epochs": selected_epochs,
             "memory_epochs": {"image": best_cls["selected_epoch"], "pixel": best_seg["selected_epoch"]},
             "selection_scores": {"classification": best_cls["selection_score"], "segmentation": best_seg["selection_score"]},
             "selection_metrics": {"classification": best_cls["selection_metric"], "segmentation": best_seg["selection_metric"]},
             "selection_components": {"classification": best_cls.get("selection_components"), "segmentation": best_seg.get("selection_components")},
             "completed_epochs": max((row["epoch"] for row in history), default=0), "history": history,
             "source_signature": signature, "validation_signature": validation_signature,
             **({"tile_protocol": _tile_protocol(config),
                 "crop_supervision": {"loss_crop": options["loss_crop"], "crop_ratio": options["crop_ratio"],
                                      "classification_uses_crops": False}} if _is_dense(config) else {}),
             "protocol": "Disjoint task parameters; image and pixel branches selected independently on all VisA TEST; matching TRAIN-only image/pixel memories"}
    legacy.atomic_save(output / "best.pt", final)
    legacy._save_json(output / "training_summary.json", {
        "model_version": legacy.model_version(model), "completed_epochs": final["completed_epochs"], "selected_epochs": selected_epochs,
        "selection_scores": final["selection_scores"], "selection_protocol": legacy.EVALUATION_PROTOCOL,
        "selection_rule": _selection_rule(config), "selection_metrics": final["selection_metrics"],
        "selection_components": final["selection_components"],
        **({"tile_protocol": _tile_protocol(config), "crop_supervision": final["crop_supervision"]} if _is_dense(config) else {}),
        "memory_source": {name: memory.state["source"] for name, memory in memories.items()},
        "memory_diagnostics": _memory_diagnostics(memories),
        "resume": "last.pt only; combined best.pt has no single-epoch optimizer state", "image_score_uses_segmentation_map": False,
    })
    if not skip_test:
        evaluate_all(model, memories, config, device, output)
    return output / "best.pt"


def evaluate_decoupled_checkpoint(checkpoint, path, overrides=None):
    _validate_v6(checkpoint, "combined_best")
    if checkpoint.get("stage") != "final":
        raise ValueError("Evaluation requires the finalized combined best.pt")
    config = copy.deepcopy(checkpoint["config"])
    for key, value in (overrides or {}).items():
        if key in ("evaluation", "backbone"):
            config[key].update(value)
        else:
            config[key] = value
    config = resolve_config(config)
    if legacy.model_version(config) != checkpoint["model_version"]:
        raise ValueError("Checkpoint requires its matching v6/v7/v8 model configuration; no cross-version evaluation")
    device, output = legacy.setup(config)
    model = legacy.CVRPM(config).to(device)
    model.load_head_state_dict(checkpoint["heads"])
    memories = _memory_bundle(checkpoint["memory"], device)
    _validate_memory_schemas(model, memories)
    with (output / "evaluation_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump({"checkpoint": str(Path(path).resolve()), **config}, handle, sort_keys=False, allow_unicode=True)
    legacy._save_json(output / "evaluation_provenance.json", {
        "checkpoint": str(Path(path).resolve()), "model_version": checkpoint["model_version"], "selected_epochs": checkpoint["selected_epochs"],
        "selection_scores": checkpoint["selection_scores"], "selection_protocol": checkpoint["selection_protocol"],
        "evaluation_protocol": legacy.EVALUATION_PROTOCOL, "evaluation_fusion": config["evaluation"]["fusion"],
        "image_fusion": _image_fusion_label(config["evaluation"]["fusion"]),
        "image_score_uses_segmentation_map": False, "split": "test_with_kvasir_all_and_cvc_paired_fallback",
        "exclude_visa": config["evaluation"]["exclude_visa"], "aggregation": "dataset",
        **({"tile_protocol": _tile_protocol(config), "selection_tile_protocol": checkpoint.get("tile_protocol"),
            "evaluation_tile_protocol": _tile_protocol(config),
            "selection_metrics": checkpoint.get("selection_metrics")} if _is_dense(config) else {}),
    })
    return evaluate_all(model, memories, config, device, output)
