"""Single-stage visual anomaly learning with spatial residual descriptors.

DINOv3 base weights stay frozen; residual token adapters inside its blocks can
learn task features. All adapters, prototypes and spatial fusion layers are
learned together from source-domain image labels and real masks.
The local residual is a descriptor of encoded features, not a blind prediction
of a missing patch; there is no separate reconstruction stage.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import TokenAdapter, build_backbone
from .refinement import EdgeGuidedDecoder, boundary_focal_loss


def imagewise_standardize(features: torch.Tensor, eps: float = .01) -> torch.Tensor:
    """Remove per-image, per-channel spatial offsets and scale, without affine state."""
    x = features.float()
    mean = x.mean(dim=(-2, -1), keepdim=True)
    variance = (x - mean).square().mean(dim=(-2, -1), keepdim=True)
    return (x - mean) * torch.rsqrt(variance.clamp_min(eps))


def local_residual(features: torch.Tensor) -> torch.Tensor:
    """Difference from valid 3x3 neighbors, excluding the center location.

    The feature map already contains encoder context. This operation does not
    remove information propagated by encoder attention.
    """
    x = features.float()
    counts = F.avg_pool2d(torch.ones_like(x[:, :1]), 3, stride=1, padding=1) * 9 - 1
    neighbor_sum = F.avg_pool2d(x, 3, stride=1, padding=1) * 9 - x
    neighbors = neighbor_sum / counts.clamp_min(1)
    return torch.where(counts > 0, x - neighbors, torch.zeros_like(x))


def pool_image_logits(logits: torch.Tensor, topk_fraction: float = .01) -> torch.Tensor:
    """Top-k mean of RAW patch logits; use the same pooling at train and test."""
    if not 0 < topk_fraction <= 1:
        raise ValueError("topk_fraction must be in (0, 1]")
    patches = logits.float().flatten(1)
    count = max(1, math.ceil(patches.shape[-1] * topk_fraction))
    return patches.topk(count, dim=-1).values.mean(dim=-1)


class SpatialResidualAdapter(nn.Module):
    """Retain appearance and add descriptors less sensitive to source-domain style."""

    def __init__(self, feature_dim, hidden_dim, projection_dim, dropout=.1,
                 norm_eps=.01, use_instance_norm=True, use_local_residual=True):
        super().__init__()
        self.norm_eps = norm_eps
        self.use_instance_norm = use_instance_norm
        self.use_local_residual = use_local_residual
        self.project = nn.Sequential(
            nn.Conv2d(feature_dim * 3, hidden_dim, 1), nn.GELU(),
            nn.Conv2d(hidden_dim, projection_dim, 1),
        )
        groups = math.gcd(projection_dim, 8)
        self.spatial_mix = nn.Sequential(
            nn.Conv2d(projection_dim, projection_dim, 3, padding=1, groups=projection_dim, bias=False),
            nn.GroupNorm(groups, projection_dim), nn.GELU(),
            nn.Conv2d(projection_dim, projection_dim, 1), nn.Dropout2d(dropout),
        )
        self.mix_scale = nn.Parameter(torch.tensor(.1))

    def descriptors(self, features):
        raw = F.normalize(features.float(), dim=1, eps=1e-6)
        style_removed = (F.normalize(imagewise_standardize(features, self.norm_eps), dim=1, eps=1e-6)
                         if self.use_instance_norm else torch.zeros_like(raw))
        residual = (F.normalize(local_residual(features), dim=1, eps=1e-6)
                    if self.use_local_residual else torch.zeros_like(raw))
        return torch.cat([raw, style_removed, residual], dim=1)

    def forward(self, features):
        hidden = self.project(self.descriptors(features))
        return hidden + self.mix_scale * self.spatial_mix(hidden)


class MultiScaleContext(nn.Module):
    """Lightweight dilated spatial context, inspired by segmentation pyramids."""

    def __init__(self, channels, dilations=(1, 2, 4), dropout=.1):
        super().__init__()
        if not dilations or any(int(d) != d or d < 1 for d in dilations):
            raise ValueError("context_dilations must contain positive integers")
        groups = math.gcd(channels, 8)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=d, dilation=d, groups=channels, bias=False),
                nn.GroupNorm(groups, channels), nn.GELU(),
            ) for d in dilations
        ])
        self.merge = nn.Sequential(
            nn.Conv2d(channels * len(dilations), channels, 1),
            nn.GroupNorm(groups, channels), nn.GELU(), nn.Dropout2d(dropout),
        )
        self.context_scale = nn.Parameter(torch.tensor(.1))

    def forward(self, features):
        return features + self.context_scale * self.merge(torch.cat([branch(features) for branch in self.branches], dim=1))


class CosineAnomalyHead(nn.Module):
    """Two learned prototypes yielding an anomaly-versus-normal cosine logit."""

    def __init__(self, channels, temperature=.1):
        super().__init__()
        if temperature <= 0:
            raise ValueError("cosine_temperature must be positive")
        self.prototypes = nn.Parameter(torch.randn(2, channels) / math.sqrt(channels))
        self.bias = nn.Parameter(torch.zeros(1))
        self.temperature = float(temperature)

    def forward(self, features):
        # Avoid score quantization while adapters run in CUDA BF16/FP16.
        with torch.autocast(device_type=features.device.type, enabled=False):
            embedding = F.normalize(features.float(), dim=1, eps=1e-6)
            prototypes = F.normalize(self.prototypes.float(), dim=-1, eps=1e-6)
            weight = (prototypes[1] - prototypes[0]).reshape(1, -1, 1, 1)
            logits = F.conv2d(embedding, weight) / self.temperature + self.bias.float().view(1, 1, 1, 1)
        return logits


def balanced_focal_loss(logits, targets, gamma=2.):
    """Class-balanced focal BCE, also accepting soft patch-coverage targets."""
    logits, targets = logits.float(), targets.float()
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probability = logits.sigmoid()
    correct = probability * targets + (1 - probability) * (1 - targets)
    focal = (1 - correct).pow(gamma) * bce
    terms = []
    for weights in (targets, 1 - targets):
        count = weights.sum()
        if count.detach().item() > 0:
            terms.append((weights * focal).sum() / count)
    return torch.stack(terms).mean() if terms else logits.sum() * 0


def positive_dice_loss(logits, masks):
    """Dice for annotated positive images; normal images are supervised by BCE."""
    positive = masks.flatten(1).sum(-1) > 0
    if not positive.any():
        return logits.sum() * 0
    predicted = logits[positive].float().sigmoid().flatten(1)
    target = masks[positive].float().flatten(1)
    overlap = (predicted * target).sum(-1)
    dice = (2 * overlap + 1) / (predicted.sum(-1) + target.sum(-1) + 1)
    return (1 - dice).mean()


def cross_image_contrastive_loss(embedding, coverage, max_samples=256, temperature=.1,
                                 normal_max_coverage=.05, anomaly_min_coverage=.5,
                                 contains_anomaly=None, image_ids=None):
    """Supervised contrastive learning with only different-image comparisons.

    Same-image patches are excluded from both positives and denominator. Mask
    boundaries are omitted; even a tiny lesion excludes a patch from normals.
    A one-image or one-class batch contributes a differentiable zero.
    """
    zero = embedding.float().sum() * 0
    b, channels, _, _ = embedding.shape
    if b < 2 or max_samples < 2:
        return zero
    features = embedding.permute(0, 2, 3, 1).reshape(-1, channels).float()
    coverage = coverage.reshape(-1)
    if image_ids is None:
        image_ids = torch.arange(b, device=embedding.device)
    image_ids = image_ids.reshape(-1).to(embedding.device)
    if len(image_ids) != b:
        raise ValueError("image_ids must contain one source image identity per batch item")
    patch_images = image_ids[:, None].expand(b, coverage.numel() // b).reshape(-1)
    normal_eligible = coverage <= normal_max_coverage
    if contains_anomaly is not None:
        normal_eligible = normal_eligible & ~contains_anomaly.reshape(-1).bool()
    normals = normal_eligible.nonzero().flatten()
    anomalies = (coverage >= anomaly_min_coverage).nonzero().flatten()
    if not len(normals) or not len(anomalies):
        return zero
    selections = []
    for pool, quota in ((normals, max_samples // 2), (anomalies, max_samples - max_samples // 2)):
        selections.append(pool[torch.randperm(len(pool), device=pool.device)[:quota]])
    selected = torch.cat(selections)
    features = F.normalize(features[selected], dim=-1, eps=1e-6)
    image_ids = patch_images[selected]
    labels = (coverage[selected] >= anomaly_min_coverage).long()
    allowed = image_ids[:, None] != image_ids[None, :]
    positive = allowed & (labels[:, None] == labels[None, :])
    negative = allowed & (labels[:, None] != labels[None, :])
    valid = positive.any(-1) & negative.any(-1)
    if not valid.any():
        return zero
    similarities = (features @ features.T) / temperature
    denominator = torch.logsumexp(similarities.masked_fill(~allowed, -10000.), dim=-1)
    log_probability = similarities - denominator[:, None]
    loss = -(log_probability * positive).sum(-1) / positive.sum(-1).clamp_min(1)
    return loss[valid].mean()


class CVRPM(nn.Module):
    """One-stage anomaly learning with optional DINOv3 token adaptation."""

    architecture_version = 4

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = build_backbone(config["backbone"])
        self.task_decoupling = bool(config["model"].get("task_decoupling", False))
        self.dense_refinement = bool(config["model"].get("dense_refinement", False))
        self.evidence_adaptation = bool(config["model"].get("evidence_adaptation", False))
        if self.dense_refinement and not self.task_decoupling:
            raise ValueError("Dense refinement requires independent classification and segmentation")
        if self.evidence_adaptation and not self.dense_refinement:
            raise ValueError("Evidence adaptation requires the independent dense segmentation architecture")
        self.architecture_version = 8 if self.evidence_adaptation else (7 if self.dense_refinement else (6 if self.task_decoupling else (5 if len(getattr(self.encoder, "task_adapters", {})) else 4)))
        self.num_layers = len(self.encoder.layers)
        opts = config["model"]
        dim = opts.get("projection_dim", 256)
        self.embedding_dim = dim
        self.seg_patch_adapters = None
        post_dim = opts.get("post_seg_adapter_dim", 0)
        if post_dim:
            if self.architecture_version != 7 or len(self.encoder.task_adapters):
                raise ValueError("Post-backbone segmentation needs V7 with internal adapters disabled")
            width = self.encoder.feature_dim
            # Keep the native patches intact for classification and the native pixel heads.
            # No skip, scale, or zero initialization of the output projection.
            self.seg_patch_adapters = nn.ModuleList([
                nn.Sequential(nn.LayerNorm(width), nn.Linear(width, post_dim),
                              nn.GELU(), nn.Linear(post_dim, width))
                for _ in range(self.num_layers)
            ])
        self.adapters = nn.ModuleList([
            SpatialResidualAdapter(
                self.encoder.feature_dim, opts.get("hidden_dim", 256), dim,
                opts.get("dropout", .1), opts.get("norm_eps", .01),
                opts.get("use_instance_norm", True), opts.get("use_local_residual", True),
            ) for _ in range(self.num_layers)
        ])
        # Legacy checkpoints have independent learned scales. V7 Post uses the
        # same arithmetic mean for predictions and retrieval descriptors.
        learned = opts.get("learn_layer_weights", True)
        self.layer_logits = nn.Parameter(torch.zeros(self.num_layers)) if learned else None
        if not learned:
            self.register_buffer("uniform_layer_weights", torch.full(
                (self.num_layers,), 1.0 / self.num_layers), persistent=False)
        self.context = (MultiScaleContext(dim, opts.get("context_dilations", [1, 2, 4]), opts.get("dropout", .1))
                        if opts.get("use_multiscale_context", True) else nn.Identity())
        temperature = opts.get("cosine_temperature", .1)
        self.auxiliary_heads = nn.ModuleList([CosineAnomalyHead(dim, temperature) for _ in range(self.num_layers)])
        self.head = CosineAnomalyHead(dim, temperature)
        if self.task_decoupling:
            width = self.encoder.feature_dim
            self.image_adapters = nn.ModuleList([
                TokenAdapter(width, opts.get("image_adapter_dim", 64),
                             opts.get("image_adapter_scale", .1), 0.) for _ in range(self.num_layers)
            ])
            if self.evidence_adaptation:
                from .evidence import MultiPrototypeHead, MultiRangeEvidence
                def image_head():
                    return MultiPrototypeHead(width, temperature, opts.get("prototype_count", 4))
                self.image_evidence = nn.ModuleList([
                    MultiRangeEvidence(opts.get("mil_fractions", [.01, .05, .2, 1.])) for _ in range(self.num_layers)
                ])
            else:
                def image_head():
                    return CosineAnomalyHead(width, temperature)
            self.image_heads = nn.ModuleList([image_head() for _ in range(self.num_layers)])
            self.image_mil_heads = nn.ModuleList([image_head() for _ in range(self.num_layers)])
            self.image_layer_logits = nn.Parameter(torch.zeros(self.num_layers)) if learned else None
            self.native_seg_heads = nn.ModuleList([CosineAnomalyHead(width, temperature) for _ in range(self.num_layers)])
        if self.dense_refinement:
            # Adding the detail branch must not shift initialization or dropout
            # RNG of the unchanged v6 classification path.
            with torch.random.fork_rng(devices=[]):
                self.detail_decoder = EdgeGuidedDecoder(dim, opts.get("detail_width", 32), opts.get("detail_max_delta", 2.))
        if self.evidence_adaptation:
            from .descriptors import FrozenGeometryMemory
            self.pixel_memory_projector = FrozenGeometryMemory(
                self.encoder.feature_dim, projection_dim=opts.get("native_memory_dim", 128),
                relation_dim=opts.get("relation_memory_dim", 64), seed=opts.get("memory_projection_seed", 1729), learned_dim=dim)

    def train(self, mode=True):
        super().train(mode)
        # The backbone controls its own modes: original DINO remains in eval,
        # but its inserted token adapters must follow the task's training mode.
        return self

    def _layer_weights(self, logits):
        return self.uniform_layer_weights if logits is None else logits.softmax(dim=0)

    def _segment(self, observed):
        b, layers, patches, width = observed.shape
        grid = math.isqrt(patches)
        if grid * grid != patches:
            raise ValueError("CV-RPM expects a square spatial patch grid")
        adapted = []
        for i, adapter in enumerate(self.adapters):
            patches_i = observed[:, i]
            if self.seg_patch_adapters is not None:
                patches_i = self.seg_patch_adapters[i](patches_i)
            adapted.append(adapter(patches_i.transpose(1, 2).reshape(b, width, grid, grid)))
        weights = self._layer_weights(self.layer_logits)
        fused = sum(weight * features for weight, features in zip(weights, adapted))
        fused = self.context(fused)
        output = {"logits": self.head(fused),
                "aux_logits": torch.stack([head(features) for head, features in zip(self.auxiliary_heads, adapted)], dim=1),
                "embedding": F.normalize(fused.float(), dim=1, eps=1e-6),
                "layer_weights": weights}
        if len(getattr(self.encoder, "task_adapters", {})):
            output["adapter_anchor_loss"] = self.encoder.adapter_regularization()
        return output

    def _classify(self, raw):
        """Separate CLS and MIL weights for every layer; no segmentation scores."""
        if self.evidence_adaptation:
            output = self._classify_evidence(raw)
            opts = self.config["training"]
            if self.training and (opts.get("loss_image_style", .25) > 0 or opts.get("loss_style_consistency", .1) > 0):
                device = raw["patch_tokens"].device
                devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
                # Reuse frozen features: style robustness adds only a head pass,
                # and cannot advance the global augmentation/dropout stream.
                with torch.random.fork_rng(devices=devices):
                    output["styled_image_logits"] = self._classify_evidence(raw, style=True)["image_logits"]
            return output
        patches, global_tokens = raw["patch_tokens"], raw["class_tokens"]
        b, _, n, width = patches.shape
        grid = math.isqrt(n)
        global_logits, mil_logits, descriptors, anchors = [], [], [], []
        for index, adapter in enumerate(self.image_adapters):
            tokens = adapter(torch.cat([global_tokens[:, index, None], patches[:, index]], dim=1))
            cls = tokens[:, 0]
            local = tokens[:, 1:].transpose(1, 2).reshape(b, width, grid, grid)
            global_logits.append(self.image_heads[index](cls[:, :, None, None]).flatten())
            mil_logits.append(pool_image_logits(self.image_mil_heads[index](local), self.config["evaluation"]["topk_fraction"]))
            descriptors.append(F.normalize(cls.float(), dim=-1, eps=1e-6))
            anchors.append(adapter.last_regularization)
        global_logits, mil_logits = torch.stack(global_logits, 1), torch.stack(mil_logits, 1)
        weights = self._layer_weights(self.image_layer_logits)
        mix = self.config["model"].get("image_mil_weight", .5)
        per_layer = (1 - mix) * global_logits + mix * mil_logits
        descriptor = sum(weight * value for weight, value in zip(weights, descriptors))
        return {"image_logits": (weights * per_layer).sum(1),
                "image_layer_logits": per_layer, "global_layer_logits": global_logits,
                "mil_layer_logits": mil_logits,
                "image_embedding": F.normalize(descriptor.float(), dim=-1, eps=1e-6),
                "image_adapter_anchor_loss": torch.stack(anchors).mean()}

    def _classify_evidence(self, raw, style=False):
        patches, global_tokens = raw["patch_tokens"], raw["class_tokens"]
        b, _, n, width = patches.shape
        grid = math.isqrt(n)
        cls_logits, mil_logits, logits, descriptors, anchors, gates = [], [], [], [], [], []
        for index, adapter in enumerate(self.image_adapters):
            tokens = torch.cat([global_tokens[:, index, None], patches[:, index]], 1)
            if style:
                strength = self.config["training"].get("feature_style_strength", .1)
                spread = tokens.detach().float().std(1, keepdim=True, unbiased=False).clamp_min(.01)
                scale = 1 + strength * (2 * torch.rand(b, 1, width, device=tokens.device) - 1)
                shift = strength * (2 * torch.rand(b, 1, width, device=tokens.device) - 1) * spread
                tokens = tokens * scale + shift
            adapted = adapter(tokens)
            cls, local = adapted[:, 0], adapted[:, 1:]
            global_logit = self.image_heads[index](cls[:, :, None, None]).flatten()
            patch_logit = self.image_mil_heads[index](local.transpose(1, 2).reshape(b, width, grid, grid))
            evidence = self.image_evidence[index](global_logit, patch_logit, local, cls)
            cls_logits.append(global_logit)
            mil_logits.append(evidence["mil_logit"])
            logits.append(evidence["logit"])
            descriptors.append(evidence["descriptor"])
            gates.append(evidence["weights"])
            anchors.append(adapter.last_regularization)
        weights = self._layer_weights(self.image_layer_logits)
        per_layer = torch.stack(logits, 1)
        descriptor = sum(weight * value for weight, value in zip(weights, descriptors))
        diversity = torch.stack([head.diversity_loss() for head in [*self.image_heads, *self.image_mil_heads]]).mean()
        return {"image_logits": (per_layer * weights).sum(1), "image_layer_logits": per_layer,
                "global_layer_logits": torch.stack(cls_logits, 1), "mil_layer_logits": torch.stack(mil_logits, 1),
                "image_embedding": F.normalize(descriptor.float(), dim=-1, eps=1e-6),
                "image_evidence_weights": torch.stack(gates, 1), "prototype_diversity_loss": diversity,
                "image_adapter_anchor_loss": torch.stack(anchors).mean(),
                "image_descriptor_schema": self.memory_descriptor_schema("image")}

    def memory_descriptor_schema(self, task):
        if not self.evidence_adaptation:
            raise ValueError("Descriptor schemas belong to evidence-adapted checkpoints")
        if task == "pixel":
            return {**self.pixel_memory_projector.schema(), "layers": list(self.encoder.layers),
                    "patch_size": self.encoder.patch_size}
        if task == "image":
            opts = self.config["model"]
            return {"family": "multirange_subcenter_image", "version": 1, "feature_dim": 2 * self.encoder.feature_dim,
                    "layers": list(self.encoder.layers), "prototype_count": opts.get("prototype_count", 4),
                    "mil_fractions": list(opts.get("mil_fractions", [.01, .05, .2, 1.])),
                    "image_adapter_dim": opts.get("image_adapter_dim", 64),
                    "image_adapter_scale": opts.get("image_adapter_scale", .1),
                    "temperature": opts.get("cosine_temperature", .1), "global_weight_bounds": [.1, .9]}
        raise ValueError(f"Unknown descriptor task: {task}")

    def forward(self, images, task=None):
        if not self.task_decoupling:
            return self._segment(self.encoder(images))
        if task not in (None, "classification", "segmentation", "embedding"):
            raise ValueError(f"Unknown task: {task}")
        output = {}
        # External adapters share a single frozen forward for both tasks. Legacy
        # checkpoints still run their adapted stream before their native pass.
        raw = self.encoder.forward_features(images, adapt=False) if self.seg_patch_adapters is not None else None
        if task != "classification":
            output = self._segment(raw["patch_tokens"] if raw is not None else self.encoder(images))
        if task == "embedding" and not self.evidence_adaptation:
            return output
        if raw is None:
            raw = self.encoder.forward_features(images, adapt=False)
        if self.evidence_adaptation and task != "classification":
            output["memory_embedding"] = self.pixel_memory_projector(output["embedding"], raw["patch_tokens"])
            output["descriptor_schema"] = self.memory_descriptor_schema("pixel")
            output["pixel_descriptor_schema"] = output["descriptor_schema"]
            if task == "embedding":
                return output
        if task != "classification":
            b, _, n, width = raw["patch_tokens"].shape
            grid = math.isqrt(n)
            native = torch.stack([
                head(raw["patch_tokens"][:, index].transpose(1, 2).reshape(b, width, grid, grid))
                for index, head in enumerate(self.native_seg_heads)
            ], dim=1).mean(1)
            mix = self.config["model"].get("native_seg_weight", .5)
            output["logits"] = (1 - mix) * output["logits"] + mix * native
            if self.dense_refinement:
                output["coarse_logits"] = output["logits"]
                output["logits"], output["refinement_delta"] = self.detail_decoder(images, output["embedding"], output["coarse_logits"])
        if task != "segmentation":
            output.update(self._classify(raw))
        return output

    def _segmentation_objective(self, output, masks, image_ids=None):
        """The same dense/coarse objective for global images and source crops."""
        opts = self.config["training"]
        with torch.autocast(device_type=masks.device.type, enabled=False):
            target = masks.float()
            logits = F.interpolate(output["logits"].float(), target.shape[-2:], mode="bilinear", align_corners=False)
            pixel = balanced_focal_loss(logits, target, opts.get("focal_gamma", 2.))
            dice = positive_dice_loss(logits, target)
            grid = output["embedding"].shape[-2:]
            coverage = F.adaptive_avg_pool2d(target, grid)
            auxiliary = torch.stack([balanced_focal_loss(layer.float(), coverage, opts.get("focal_gamma", 2.))
                                     for layer in output["aux_logits"].unbind(1)]).mean()
            contrastive = cross_image_contrastive_loss(
                output["embedding"], coverage, max_samples=opts.get("contrastive_samples", 256),
                temperature=opts.get("contrastive_temperature", .1),
                normal_max_coverage=self.config["memory"]["normal_max_coverage"],
                anomaly_min_coverage=self.config["memory"]["anomaly_min_coverage"],
                contains_anomaly=F.adaptive_max_pool2d(target, grid) > 0, image_ids=image_ids)
            total = (opts.get("loss_pixel", 1.) * pixel + opts.get("loss_dice", 1.) * dice
                     + opts.get("loss_aux", .25) * auxiliary + opts.get("loss_contrastive", .1) * contrastive)
            values = {"pixel_loss": pixel, "dice_loss": dice, "aux_loss": auxiliary, "contrastive_loss": contrastive}
            if "adapter_anchor_loss" in output:
                values["adapter_anchor_loss"] = output["adapter_anchor_loss"]
                total = total + opts.get("loss_adapter_anchor", .01) * output["adapter_anchor_loss"]
            if self.dense_refinement:
                coarse_logits = F.interpolate(output["coarse_logits"].float(), target.shape[-2:], mode="bilinear", align_corners=False)
                coarse = balanced_focal_loss(coarse_logits, target, opts.get("focal_gamma", 2.)) + positive_dice_loss(coarse_logits, target)
                boundary = boundary_focal_loss(logits, target, opts.get("focal_gamma", 2.))
                refinement = output["refinement_delta"].float().square().mean()
                total = total + opts.get("loss_coarse", .5) * coarse + opts.get("loss_boundary", .2) * boundary + opts.get("loss_refinement", .01) * refinement
                values.update(coarse_loss=coarse, boundary_loss=boundary, refinement_loss=refinement)
            if self.evidence_adaptation:
                from .ranking import region_ranking_loss, normal_tail_loss
                hard = opts.get("rank_hard_fraction", .01)
                region = region_ranking_loss(logits, target, margin=opts.get("rank_margin", 1.), hard_fraction=hard,
                                              positive_fraction=opts.get("rank_positive_fraction", .25),
                                              max_regions_per_image=opts.get("rank_max_regions", 64))
                normal_tail = normal_tail_loss(logits, target, hard_fraction=hard)
                total = total + opts.get("loss_region_rank", .1) * region + opts.get("loss_normal_tail", .1) * normal_tail
                values.update(region_rank_loss=region, normal_tail_loss=normal_tail)
        return {"loss": total, "segmentation_loss": total, **values}

    def segmentation_loss(self, images, masks, image_ids=None):
        if not self.task_decoupling:
            raise ValueError("Segmentation-only crop training requires a decoupled model")
        masks = masks.to(device=images.device, dtype=torch.float32)
        if masks.ndim != 4 or masks.shape[:2] != (len(images), 1):
            raise ValueError("Training masks must have shape [B,1,H,W]")
        return self._segmentation_objective(self(images, task="segmentation"), masks, image_ids)

    def loss(self, images, masks, labels, image_ids=None):
        """Joint objective; no staged freezing, bank loss, or cached train features."""
        if masks.ndim != 4 or masks.shape[:2] != (len(images), 1):
            raise ValueError("Training masks must have shape [B,1,H,W]")
        labels = labels.reshape(-1).to(device=images.device, dtype=torch.float32)
        if labels.shape[0] != len(images) or not ((labels == 0) | (labels == 1)).all():
            raise ValueError("Joint training requires one binary image label per image")
        output = self(images)
        opts = self.config["training"]
        if self.dense_refinement:
            segmentation = self._segmentation_objective(output, masks.to(images.device), image_ids)
            with torch.autocast(device_type=images.device.type, enabled=False):
                image = F.binary_cross_entropy_with_logits(output["image_logits"].float(), labels)
                targets = labels[:, None].expand_as(output["image_layer_logits"])
                image_aux = .5 * (F.binary_cross_entropy_with_logits(output["global_layer_logits"].float(), targets)
                                  + F.binary_cross_entropy_with_logits(output["mil_layer_logits"].float(), targets))
                classification = opts.get("loss_image", 1.) * image + opts.get("loss_image_aux", .25) * image_aux + opts.get("loss_adapter_anchor", .01) * output["image_adapter_anchor_loss"]
                extras = {}
                if self.evidence_adaptation:
                    diversity = output["prototype_diversity_loss"]
                    classification = classification + opts.get("loss_prototype_diversity", .01) * diversity
                    extras["prototype_diversity_loss"] = diversity
                    if "styled_image_logits" in output:
                        styled = output["styled_image_logits"].float()
                        style = F.binary_cross_entropy_with_logits(styled, labels)
                        consistency = F.mse_loss(styled.sigmoid(), output["image_logits"].float().sigmoid().detach())
                        classification = classification + opts.get("loss_image_style", .25) * style + opts.get("loss_style_consistency", .1) * consistency
                        extras.update(image_style_loss=style, style_consistency_loss=consistency)
            return {**segmentation, **extras, "loss": segmentation["loss"] + classification,
                    "classification_loss": classification, "image_loss": image, "image_aux_loss": image_aux,
                    "image_adapter_anchor_loss": output["image_adapter_anchor_loss"]}
        with torch.autocast(device_type=images.device.type, enabled=False):
            target = masks.to(device=images.device, dtype=torch.float32)
            logits = F.interpolate(output["logits"].float(), target.shape[-2:], mode="bilinear", align_corners=False)
            pixel = balanced_focal_loss(logits, target, opts.get("focal_gamma", 2.))
            dice = positive_dice_loss(logits, target)
            image_logits = (output["image_logits"] if self.task_decoupling else
                            pool_image_logits(output["logits"], self.config["evaluation"]["topk_fraction"]))
            image = F.binary_cross_entropy_with_logits(image_logits, labels)
            coverage = F.adaptive_avg_pool2d(target, output["logits"].shape[-2:])
            auxiliary = torch.stack([
                balanced_focal_loss(layer.float(), coverage, opts.get("focal_gamma", 2.))
                for layer in output["aux_logits"].unbind(dim=1)
            ]).mean()
            contrastive = cross_image_contrastive_loss(
                output["embedding"], coverage,
                max_samples=opts.get("contrastive_samples", 256),
                temperature=opts.get("contrastive_temperature", .1),
                normal_max_coverage=self.config["memory"]["normal_max_coverage"],
                anomaly_min_coverage=self.config["memory"]["anomaly_min_coverage"],
                contains_anomaly=F.adaptive_max_pool2d(target, output["logits"].shape[-2:]) > 0,
                image_ids=image_ids,
            )
            segmentation = (opts.get("loss_pixel", 1.) * pixel + opts.get("loss_dice", 1.) * dice
                            + opts.get("loss_contrastive", .1) * contrastive + opts.get("loss_aux", .25) * auxiliary)
            anchor = output.get("adapter_anchor_loss")
            if anchor is not None:
                segmentation = segmentation + opts.get("loss_adapter_anchor", .01) * anchor
            classification = opts.get("loss_image", 1.) * image
            if self.task_decoupling:
                targets = labels[:, None].expand_as(output["image_layer_logits"])
                image_aux = .5 * (F.binary_cross_entropy_with_logits(output["global_layer_logits"], targets)
                                  + F.binary_cross_entropy_with_logits(output["mil_layer_logits"], targets))
                classification = (classification + opts.get("loss_image_aux", .25) * image_aux
                                  + opts.get("loss_adapter_anchor", .01) * output["image_adapter_anchor_loss"])
            total = segmentation + classification
        losses = {"loss": total, "pixel_loss": pixel, "dice_loss": dice, "image_loss": image,
                  "contrastive_loss": contrastive, "aux_loss": auxiliary}
        if anchor is not None:
            losses["adapter_anchor_loss"] = anchor
        if self.task_decoupling:
            losses.update(classification_loss=classification, segmentation_loss=segmentation,
                          image_aux_loss=image_aux, image_adapter_anchor_loss=output["image_adapter_anchor_loss"])
        return losses

    @staticmethod
    def _classification_key(key):
        return key.startswith(("image_adapters.", "image_heads.", "image_mil_heads.", "image_evidence.")) or key == "image_layer_logits"

    def task_state_dict(self, task):
        if not self.task_decoupling or task not in ("classification", "segmentation"):
            raise ValueError("Task snapshots require a decoupled classification or segmentation task")
        classification = task == "classification"
        return {key: value for key, value in self.head_state_dict().items()
                if self._classification_key(key) == classification}

    def load_task_state_dict(self, state, task):
        expected = self.task_state_dict(task)
        if set(expected) != set(state):
            raise ValueError(f"Incompatible {task} weights: missing={sorted(set(expected)-set(state))}, "
                             f"unexpected={sorted(set(state)-set(expected))}")
        self.load_state_dict(state, strict=False)

    def head_state_dict(self):
        # Keep the small learned token adapters, never the frozen 1.2 GB base.
        return {key: value.detach().cpu().clone() for key, value in self.state_dict().items()
                if not key.startswith("encoder.") or key.startswith("encoder.task_adapters.")}

    def load_head_state_dict(self, state):
        loaded = self.load_state_dict(state, strict=False)
        missing = [key for key in loaded.missing_keys
                   if not key.startswith("encoder.") or key.startswith("encoder.task_adapters.")]
        if missing or loaded.unexpected_keys:
            raise ValueError(f"Incompatible single-stage CV-RPM v{self.architecture_version} checkpoint: "
                             f"missing={missing}, unexpected={loaded.unexpected_keys}. "
                             "An adapter-enabled model requires its trained token adapters.")
