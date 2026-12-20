"""Single-stage CV-RPM configuration; target domains never choose settings."""
from __future__ import annotations

import copy
import math
from numbers import Real
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
POST_RECIPE = ROOT / "configs/v7_post.yaml"
LEGACY_RECIPE = ROOT / "configs/v7_dense_10epochs.yaml"

# Fallback values for partial historical recipes and legacy checkpoints.
DEFAULTS = {
    "data_root": "data", "output_dir": "runs/cvrpm_v7_dense_10epochs", "image_size": 512,
    "seed": 42, "device": "auto", "num_workers": 0, "cpu_threads": 8,
    "backbone": {"repo": "DINOv3", "weights": "pretrained/DINOv3-Large", "arch": "vitl16", "layers": [5, 11, 17, 23],
                 "adapter": {"enabled": True, "bottleneck_dim": 64, "layers": None,
                             "scale": .1, "dropout": 0., "gradient_checkpointing": True}},
    "model": {"hidden_dim": 256, "projection_dim": 256, "dropout": .1,
              "context_dilations": [1, 2, 4], "cosine_temperature": .1, "norm_eps": .01,
              "use_instance_norm": True, "use_local_residual": True, "use_multiscale_context": True,
              "task_decoupling": True, "image_adapter_dim": 64, "image_adapter_scale": .1,
              "image_mil_weight": .5, "native_seg_weight": .5, "dense_refinement": True,
              "detail_width": 32, "detail_max_delta": 2., "evidence_adaptation": False,
              "post_seg_adapter_dim": 0, "learn_layer_weights": True,
              "prototype_count": 4, "mil_fractions": [.01, .05, .2, 1.],
              "native_memory_dim": 128, "relation_memory_dim": 64, "memory_projection_seed": 1729},
    "training": {"epochs": 10, "batch_size": 8, "learning_rate": .0002,
                 "weight_decay": .0001, "min_lr": .000002, "amp": True, "grad_clip": 1.,
                 "balanced_sampling": True, "augmentation": True,
                 "loss_pixel": 1., "loss_dice": 1., "loss_image": 1., "loss_aux": .25,
                 "loss_contrastive": .1, "focal_gamma": 2., "loss_adapter_anchor": .01,
                 "adapter_learning_rate": .00002, "adapter_min_lr": .0000002,
                 "contrastive_samples": 256, "contrastive_temperature": .1, "loss_image_aux": .25,
                 "loss_coarse": .5, "loss_boundary": .2, "loss_refinement": .01,
                 "loss_crop": .5, "crop_ratio": .625,
                 "loss_region_rank": .1, "loss_normal_tail": .1, "rank_margin": 1.,
                 "rank_hard_fraction": .01, "rank_positive_fraction": .25, "rank_max_regions": 64,
                 "loss_prototype_diversity": .01, "loss_image_style": .25,
                 "loss_style_consistency": .1, "feature_style_strength": .1},
    "memory": {"bank_size": 1024, "knn": 3, "patches_per_image": 32,
               "cache_per_category_per_label": 1024, "coreset_candidates_per_category": 512,
               "calibration_samples": 2048, "normal_max_coverage": .05, "anomaly_min_coverage": .5,
               "strategy": "routed", "route_topk": 2, "query_chunk_size": 256, "image_bank_size": 256, "crop_views": 1},
    "evaluation": {"batch_size": 8, "topk_fraction": .01, "fusion": "hybrid", "blend": .5,
                   "image_memory_blend": .25, "pixel_fusion": "transfer",
                   "pixel_bins": 65536, "max_fpr": .3, "save_maps": False, "ablations": False, "exclude_visa": False,
                   "tile_inference": False, "tile_ratio": .625, "tile_blend": .5},
}


def _merge(base, update):
    for key, value in update.items():
        if key not in base:
            raise ValueError(f"Unknown configuration key: {key}. Old two-stage configurations must be replaced.")
        if isinstance(value, dict) and isinstance(base[key], dict):
            _merge(base[key], value)
        else:
            base[key] = value


def load_config(path=None, overrides=None):
    config = copy.deepcopy(DEFAULTS)
    with open(POST_RECIPE if path is None else path, encoding="utf-8") as handle:
        _merge(config, yaml.safe_load(handle) or {})
    if overrides:
        _merge(config, overrides)
    return resolve_config(config)


def resolve_config(config):
    config = copy.deepcopy(config)
    # Evaluating a legacy checkpoint must never silently create new adapters.
    adapter_defaults = copy.deepcopy(DEFAULTS["backbone"]["adapter"])
    adapter_defaults["enabled"] = False
    adapter_defaults.update(config["backbone"].get("adapter", {}))
    config["backbone"]["adapter"] = adapter_defaults
    for key in ("adapter_learning_rate", "adapter_min_lr", "loss_adapter_anchor", "loss_image_aux"):
        config["training"].setdefault(key, DEFAULTS["training"][key])
    config["model"].setdefault("task_decoupling", False)
    config["model"].setdefault("dense_refinement", False)
    config["model"].setdefault("evidence_adaptation", False)
    # An untagged checkpoint keeps its original architecture and scoring.
    for key in ("learn_layer_weights", "use_multiscale_context"):
        if not isinstance(config["model"].setdefault(key, True), bool):
            raise ValueError(f"model.{key} must be a boolean")
    post_dim = config["model"].setdefault("post_seg_adapter_dim", 0)
    pixel_fusion = config["evaluation"].setdefault("pixel_fusion", "transfer")
    if not isinstance(config["evaluation"].setdefault("exclude_visa", False), bool):
        raise ValueError("evaluation.exclude_visa must be a boolean")
    if config["evaluation"]["exclude_visa"] and not config["model"]["task_decoupling"]:
        raise ValueError("evaluation.exclude_visa requires a decoupled model")
    if isinstance(post_dim, bool) or not isinstance(post_dim, int) or post_dim < 0:
        raise ValueError("model.post_seg_adapter_dim must be a nonnegative integer")
    if pixel_fusion not in ("transfer", "direct"):
        raise ValueError("evaluation.pixel_fusion must be transfer or direct")
    if post_dim and adapter_defaults["enabled"]:
        raise ValueError("Post-backbone patch adapters require backbone.adapter.enabled=false")
    if (post_dim or pixel_fusion == "direct") and (
            not config["model"]["dense_refinement"] or config["model"]["evidence_adaptation"]):
        raise ValueError("Post-backbone patch adapters and direct fusion require dense V7")
    for key in ("prototype_count", "mil_fractions", "native_memory_dim", "relation_memory_dim", "memory_projection_seed"):
        config["model"].setdefault(key, copy.deepcopy(DEFAULTS["model"][key]))
    for key in ("loss_region_rank", "loss_normal_tail", "rank_margin", "rank_hard_fraction", "rank_positive_fraction", "rank_max_regions",
                "loss_prototype_diversity", "loss_image_style", "loss_style_consistency", "feature_style_strength"):
        config["training"].setdefault(key, DEFAULTS["training"][key])
    if not isinstance(config["model"]["evidence_adaptation"], bool):
        raise ValueError("model.evidence_adaptation must be a boolean")
    if config["model"]["evidence_adaptation"] and not config["model"]["dense_refinement"]:
        raise ValueError("Evidence adaptation requires dense_refinement")
    for key in ("prototype_count", "native_memory_dim", "relation_memory_dim"):
        value = config["model"][key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"model.{key} must be a positive integer")
    projection_seed = config["model"]["memory_projection_seed"]
    if isinstance(projection_seed, bool) or not isinstance(projection_seed, int) or not 0 <= projection_seed < 2**63:
        raise ValueError("model.memory_projection_seed must be a valid nonnegative integer seed")
    fractions = config["model"]["mil_fractions"]
    if (not isinstance(fractions, list) or not fractions or
            any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) or not 0 < v <= 1 for v in fractions)
            or fractions != sorted(set(fractions))):
        raise ValueError("model.mil_fractions must be increasing unique fractions in (0,1]")
    for key in ("loss_region_rank", "loss_normal_tail", "rank_margin", "rank_hard_fraction", "rank_positive_fraction",
                "loss_prototype_diversity", "loss_image_style", "loss_style_consistency", "feature_style_strength"):
        value = config["training"][key]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError(f"training.{key} must be finite and nonnegative")
    if any(not 0 < config["training"][key] <= 1 for key in ("rank_hard_fraction", "rank_positive_fraction")):
        raise ValueError("Ranking sample fractions must lie in (0,1]")
    if config["training"]["feature_style_strength"] >= 1:
        raise ValueError("feature_style_strength must lie in [0,1)")
    regions = config["training"]["rank_max_regions"]
    if isinstance(regions, bool) or not isinstance(regions, int) or regions < 1:
        raise ValueError("training.rank_max_regions must be a positive integer")
    for key in ("detail_width", "detail_max_delta"):
        config["model"].setdefault(key, DEFAULTS["model"][key])
    for key in ("loss_coarse", "loss_boundary", "loss_refinement", "loss_crop", "crop_ratio"):
        config["training"].setdefault(key, DEFAULTS["training"][key])
    config["memory"].setdefault("crop_views", 0)
    for key in ("tile_inference", "tile_ratio", "tile_blend"):
        config["evaluation"].setdefault(key, DEFAULTS["evaluation"][key])
    if not isinstance(config["model"]["dense_refinement"], bool) or not isinstance(config["evaluation"]["tile_inference"], bool):
        raise ValueError("dense_refinement and tile_inference must be booleans")
    if config["model"]["dense_refinement"] and not config["model"]["task_decoupling"]:
        raise ValueError("Dense refinement requires independent tasks")
    width = config["model"]["detail_width"]
    if isinstance(width, bool) or not isinstance(width, int) or width < 4:
        raise ValueError("model.detail_width must be an integer >=4")
    max_delta = config["model"]["detail_max_delta"]
    if isinstance(max_delta, bool) or not isinstance(max_delta, Real) or not math.isfinite(max_delta) or max_delta <= 0:
        raise ValueError("model.detail_max_delta must be finite and positive")
    views = config["memory"]["crop_views"]
    if isinstance(views, bool) or not isinstance(views, int) or views < 0:
        raise ValueError("memory.crop_views must be a nonnegative integer")
    for key in ("loss_coarse", "loss_boundary", "loss_refinement", "loss_crop", "crop_ratio"):
        value = config["training"][key]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError(f"training.{key} must be finite and nonnegative")
    if not 0 < config["training"]["crop_ratio"] <= 1:
        raise ValueError("training.crop_ratio must lie in (0,1]")
    for key in ("tile_ratio", "tile_blend"):
        value = config["evaluation"][key]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"evaluation.{key} must be finite")
    if not 0 < config["evaluation"]["tile_ratio"] <= 1 or not 0 <= config["evaluation"]["tile_blend"] <= 1:
        raise ValueError("tile_ratio must lie in (0,1] and tile_blend in [0,1]")
    for key in ("image_adapter_dim", "image_adapter_scale", "image_mil_weight", "native_seg_weight"):
        config["model"].setdefault(key, DEFAULTS["model"][key])
    config["memory"].setdefault("strategy", "global")
    for key in ("route_topk", "query_chunk_size", "image_bank_size"):
        config["memory"].setdefault(key, DEFAULTS["memory"][key])
    config["evaluation"].setdefault("image_memory_blend", DEFAULTS["evaluation"]["image_memory_blend"])
    if not isinstance(config["model"]["task_decoupling"], bool):
        raise ValueError("model.task_decoupling must be a boolean")
    if config["memory"]["strategy"] not in ("global", "routed"):
        raise ValueError("memory.strategy must be global or routed")
    for key in ("route_topk", "query_chunk_size", "image_bank_size"):
        value = config["memory"][key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"memory.{key} must be a positive integer")
    dim = config["model"]["image_adapter_dim"]
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
        raise ValueError("model.image_adapter_dim must be a positive integer")
    for key in ("image_adapter_scale", "image_mil_weight", "native_seg_weight"):
        value = config["model"][key]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"model.{key} must be finite")
    if config["model"]["image_adapter_scale"] <= 0:
        raise ValueError("model.image_adapter_scale must be positive")
    if any(not 0 <= config["model"][key] <= 1 for key in ("image_mil_weight", "native_seg_weight")):
        raise ValueError("Task mixture weights must lie in [0,1]")
    if not 0 <= config["evaluation"]["image_memory_blend"] <= 1:
        raise ValueError("evaluation.image_memory_blend must lie in [0,1]")
    adapter = config["backbone"]["adapter"]
    if any(not isinstance(adapter[key], bool) for key in ("enabled", "gradient_checkpointing")):
        raise ValueError("backbone.adapter enabled and gradient_checkpointing must be booleans")
    if isinstance(adapter["bottleneck_dim"], bool) or not isinstance(adapter["bottleneck_dim"], int) or adapter["bottleneck_dim"] < 1:
        raise ValueError("backbone.adapter.bottleneck_dim must be a positive integer")
    if adapter["layers"] is not None:
        layers = adapter["layers"]
        if (not isinstance(layers, list) or not layers or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in layers)
                or layers != sorted(set(layers))):
            raise ValueError("backbone.adapter.layers must be null or unique increasing nonnegative block indices")
    for key in ("scale", "dropout"):
        if isinstance(adapter[key], bool) or not isinstance(adapter[key], Real) or not math.isfinite(adapter[key]):
            raise ValueError(f"backbone.adapter.{key} must be finite")
    if adapter["scale"] <= 0 or not 0 <= adapter["dropout"] < 1:
        raise ValueError("backbone.adapter needs scale > 0 and dropout in [0,1)")
    for key in ("data_root", "output_dir"):
        config[key] = str((ROOT / config[key]).resolve())
    for key in ("repo", "weights"):
        if config["backbone"][key]:
            config["backbone"][key] = str((ROOT / config["backbone"][key]).resolve())
    size = config["image_size"]
    patch_size = config["backbone"].get("patch_size", 16)
    if not isinstance(size, int) or size <= 0 or size % patch_size:
        raise ValueError(f"image_size must be a positive multiple of patch size {patch_size}; use 512 instead of 518")
    for section, keys in [("training", ["epochs", "batch_size", "contrastive_samples"]),
                          ("memory", ["bank_size", "knn", "patches_per_image", "cache_per_category_per_label", "coreset_candidates_per_category", "calibration_samples"]),
                          ("evaluation", ["batch_size"])]:
        if any(not isinstance(config[section][key], int) or config[section][key] < 1 for key in keys):
            raise ValueError(f"{section} counts must be positive integers")
    if not 0 < config["evaluation"]["topk_fraction"] <= 1:
        raise ValueError("topk_fraction must be in (0,1]")
    if not 0 <= config["evaluation"]["blend"] <= 1:
        raise ValueError("blend must be in [0,1]")
    if config["evaluation"]["fusion"] not in ("head", "memory", "hybrid"):
        raise ValueError("v4 fusion must be head, memory, or hybrid")
    if not 0 <= config["memory"]["normal_max_coverage"] < config["memory"]["anomaly_min_coverage"] <= 1:
        raise ValueError("Patch coverage thresholds must leave an ambiguous boundary interval")
    if config["model"]["projection_dim"] < 8 or config["model"]["hidden_dim"] < 8:
        raise ValueError("hidden_dim and projection_dim must be >=8")
    if not 0 <= config["model"]["dropout"] < 1:
        raise ValueError("dropout must be in [0,1)")
    if any(config["model"][key] <= 0 for key in ("cosine_temperature", "norm_eps")):
        raise ValueError("Model temperatures/epsilons must be positive")
    if not config["model"]["context_dilations"] or any(not isinstance(x, int) or x < 1 for x in config["model"]["context_dilations"]):
        raise ValueError("context_dilations must be nonempty positive integers")
    train = config["training"]
    for key in ("adapter_learning_rate", "adapter_min_lr", "loss_adapter_anchor", "loss_image_aux"):
        if isinstance(train[key], bool) or not isinstance(train[key], Real) or not math.isfinite(train[key]):
            raise ValueError(f"training.{key} must be finite")
    if not 0 < train["adapter_min_lr"] <= train["adapter_learning_rate"] or min(train["loss_adapter_anchor"], train["loss_image_aux"]) < 0:
        raise ValueError("Adapter learning rates must be positive with min_lr <= learning_rate; anchor weight must be nonnegative")
    if not 0 < train["min_lr"] <= train["learning_rate"] or train["contrastive_temperature"] <= 0:
        raise ValueError("Learning rates and contrastive temperature must be positive; min_lr <= learning_rate")
    if any(train[key] < 0 for key in ("loss_pixel", "loss_dice", "loss_image", "loss_aux", "loss_contrastive", "weight_decay", "focal_gamma")):
        raise ValueError("Loss weights, focal_gamma, and weight_decay must be nonnegative")
    if train["loss_pixel"] + train["loss_dice"] + train["loss_image"] <= 0:
        raise ValueError("At least one main supervised loss must be enabled")
    if config["num_workers"] < 0 or config["cpu_threads"] < 1:
        raise ValueError("num_workers must be >=0 and cpu_threads >=1")
    return config
