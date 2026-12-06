"""Offline DINOv3 with a frozen base and optional trainable token adapters.

The official Meta implementation is imported from the existing local checkout.
Hugging Face safetensors are converted explicitly, including split q/k/v weights,
so loading never needs network access or a Transformers installation.
"""
from __future__ import annotations

import json
import sys
import warnings
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


def _validate_layers(layers, depth: int) -> tuple[int, ...]:
    layers = tuple(int(i) for i in layers)
    if not layers or tuple(sorted(set(layers))) != layers:
        raise ValueError("backbone.layers must be nonempty, unique, increasing zero-based block indices")
    if layers[0] < 0 or layers[-1] >= depth:
        raise ValueError(f"Requested layers {layers} outside backbone depth {depth}")
    return layers


def _check_input(images: Tensor, masks: Tensor | None, patch_size: int) -> None:
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("Expected images shaped [B,3,H,W]")
    if images.shape[2] % patch_size or images.shape[3] % patch_size:
        raise ValueError(f"Image height and width must be divisible by patch size {patch_size}")
    n = (images.shape[2] // patch_size) * (images.shape[3] // patch_size)
    if masks is not None and (masks.shape != (images.shape[0], n) or masks.dtype != torch.bool):
        raise ValueError(f"masks must be boolean [B,N] = {(images.shape[0], n)}; True means hidden")


def _hf_config(config: dict) -> dict:
    if config.get("model_type") != "dinov3_vit":
        raise ValueError("The supplied directory is not a DINOv3 ViT checkpoint")
    if config.get("use_gated_mlp", False) or config.get("hidden_act", "gelu") != "gelu":
        raise ValueError("This loader supports the supplied DINOv3-Large GELU architecture; gated MLP needs a separate adapter")
    if config.get("layer_norm_eps", 1e-5) not in (1e-5, 1e-6):
        raise ValueError("Unsupported DINOv3 layer_norm_eps")
    return dict(
        img_size=config.get("image_size", 224), patch_size=config["patch_size"],
        in_chans=config.get("num_channels", 3), embed_dim=config["hidden_size"],
        depth=config["num_hidden_layers"], num_heads=config["num_attention_heads"],
        ffn_ratio=config["intermediate_size"] / config["hidden_size"],
        qkv_bias=True, proj_bias=config.get("proj_bias", True),
        ffn_bias=config.get("mlp_bias", True), layerscale_init=config.get("layerscale_value", 1e-5),
        norm_layer="layernormbf16" if config.get("layer_norm_eps", 1e-5) == 1e-5 else "layernorm",
        ffn_layer="mlp", n_storage_tokens=config.get("num_register_tokens", 4),
        mask_k_bias=not config.get("key_bias", False),
        pos_embed_rope_base=config.get("rope_theta", 100.0),
        pos_embed_rope_normalize_coords="separate", pos_embed_rope_dtype="fp32",
        pos_embed_rope_rescale_coords=config.get("pos_embed_rescale", 2.0),
        pos_embed_rope_shift_coords=config.get("pos_embed_shift"),
        pos_embed_rope_jitter_coords=config.get("pos_embed_jitter"),
    )


def _convert_hf_weights(weights: Path, config: dict, model: nn.Module) -> dict[str, Tensor]:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError("Install safetensors to read the local DINOv3 checkpoint") from exc
    state = {}
    consumed = set()
    with safe_open(str(weights), framework="pt", device="cpu") as source:
        keys = set(source.keys())

        def get(key):
            consumed.add(key)
            return source.get_tensor(key)

        for local, hf in {
            "cls_token": "embeddings.cls_token", "mask_token": "embeddings.mask_token",
            "storage_tokens": "embeddings.register_tokens",
            "patch_embed.proj.weight": "embeddings.patch_embeddings.weight",
            "patch_embed.proj.bias": "embeddings.patch_embeddings.bias",
            "norm.weight": "norm.weight", "norm.bias": "norm.bias",
        }.items():
            if local == "storage_tokens" and not config.get("num_register_tokens", 4):
                continue
            value = get(hf)
            state[local] = value.reshape(1, -1) if local == "mask_token" else value
        width = config["hidden_size"]
        for i in range(config["num_hidden_layers"]):
            src, dst = f"layer.{i}.", f"blocks.{i}."
            state[dst + "attn.qkv.weight"] = torch.cat([
                get(src + f"attention.{part}_proj.weight") for part in ("q", "k", "v")
            ])
            bias = []
            for part, enabled in (("q", config.get("query_bias", True)),
                                  ("k", config.get("key_bias", False)),
                                  ("v", config.get("value_bias", True))):
                bias.append(get(src + f"attention.{part}_proj.bias") if enabled else torch.zeros(width))
            state[dst + "attn.qkv.bias"] = torch.cat(bias)
            if not config.get("key_bias", False):
                state[dst + "attn.qkv.bias_mask"] = torch.cat([torch.ones(width), torch.zeros(width), torch.ones(width)])
            pairs = {
                "attn.proj.weight": "attention.o_proj.weight",
                "attn.proj.bias": "attention.o_proj.bias",
                "ls1.gamma": "layer_scale1.lambda1", "ls2.gamma": "layer_scale2.lambda1",
                "mlp.fc1.weight": "mlp.up_proj.weight", "mlp.fc1.bias": "mlp.up_proj.bias",
                "mlp.fc2.weight": "mlp.down_proj.weight", "mlp.fc2.bias": "mlp.down_proj.bias",
                "norm1.weight": "norm1.weight", "norm1.bias": "norm1.bias",
                "norm2.weight": "norm2.weight", "norm2.bias": "norm2.bias",
            }
            expected = model.state_dict()
            for local, hf in pairs.items():
                if dst + local in expected:
                    state[dst + local] = get(src + hf)
        if keys != consumed:
            raise ValueError(f"Unexpected unconverted Hugging Face checkpoint keys: {sorted(keys - consumed)}")
    # HF recomputes rotary periods and has no persistent equivalent in its file.
    head_dim = config["hidden_size"] // config["num_attention_heads"]
    state["rope_embed.periods"] = config.get("rope_theta", 100.0) ** (
        2 * torch.arange(head_dim // 4, dtype=torch.float32) / (head_dim // 2)
    )
    return state


class TokenAdapter(nn.Module):
    """Small trainable token residual with an exactly identity initialization."""

    def __init__(self, feature_dim: int, bottleneck_dim: int, scale: float, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(feature_dim)
        self.down = nn.Linear(feature_dim, bottleneck_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.up = nn.Linear(bottleneck_dim, feature_dim)
        self.scale = float(scale)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.last_regularization: Tensor | None = None

    def forward(self, tokens: Tensor) -> Tensor:
        residual = self.scale * self.up(self.dropout(self.activation(self.down(self.norm(tokens)))))
        # Normalize squared change by the detached input's squared RMS. Keeping
        # only this scalar avoids retaining another full token tensor for loss.
        self.last_regularization = residual.float().square().mean() / tokens.detach().float().square().mean().clamp_min(1e-6)
        return tokens + residual


class _AdapterBackbone(nn.Module):
    """Adapter utilities shared by the real encoder and the small test encoder."""

    def _init_adapters(self, config: Mapping, depth: int) -> None:
        options = config.get("adapter") or {}
        enabled = options.get("enabled", False)
        self.gradient_checkpointing = bool(options.get("gradient_checkpointing", True))
        selected = options.get("layers")
        selected = _validate_layers(self.layers if selected is None else selected, depth) if enabled else ()
        if selected and selected[-1] > self.layers[-1]:
            raise ValueError("Adapter layers cannot follow the last exported backbone layer")
        self.task_adapters = nn.ModuleDict({
            str(index): TokenAdapter(self.feature_dim, int(options.get("bottleneck_dim", 64)),
                                     float(options.get("scale", .1)), float(options.get("dropout", 0.)))
            for index in selected
        })

    def adapter_regularization(self) -> Tensor:
        """Mean relative squared residual from each adapter's latest forward.

        The scalar remains differentiable when the latest forward ran with
        gradients. A new adapted forward replaces it, including inference
        forwards. A frozen ``forward_features(..., adapt=False)`` leaves it
        untouched so an independent classification pass preserves this loss.
        """
        values = [adapter.last_regularization for adapter in self.task_adapters.values()
                  if adapter.last_regularization is not None]
        if values:
            return torch.stack(values).mean()
        return next(self.parameters()).new_zeros(())

    def _reset_adapter_regularization(self) -> None:
        for adapter in self.task_adapters.values():
            adapter.last_regularization = None

    def _run_frozen_block(self, block: nn.Module, tokens: Tensor, rope=None) -> Tensor:
        # Bind both block and RoPE in this invocation's closure. Backward can
        # recompute it long after the outer encoder loop has advanced.
        def run(x, current_block=block, current_rope=rope):
            return current_block(x, current_rope)

        if not torch.is_grad_enabled() or not tokens.requires_grad:
            with torch.no_grad():
                return run(tokens)
        if self.training and self.gradient_checkpointing:
            return checkpoint(run, tokens, use_reentrant=False)
        return run(tokens)


class FrozenDINOv3(_AdapterBackbone):
    """Spatial features [batch, selected_layers, patches, channels].

    ``layers`` contains zero-based block indices. ``masks=True`` replaces patch
    embeddings by the pretrained mask token *before the first attention block*.
    DINO's CLS and register tokens are never returned as spatial features.
    Original parameters remain frozen; optional residual adapters learn inside
    the token stream and can backpropagate through subsequent frozen blocks.
    """

    def __init__(self, config: Mapping | None = None, **kwargs):
        super().__init__()
        cfg = {**(dict(config) if config else {}), **kwargs}
        repo = Path(cfg.get("repo", "DINOv3")).expanduser().resolve()
        if not (repo / "dinov3" / "models" / "vision_transformer.py").is_file():
            raise FileNotFoundError(f"Local DINOv3 repository not found at {repo}")
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from dinov3.models.vision_transformer import DinoVisionTransformer

        weights = Path(cfg.get("weights", "pretrained/DINOv3-Large")).expanduser().resolve()
        hf_directory = weights if weights.is_dir() else weights.parent
        is_hf = weights.is_dir() or weights.suffix == ".safetensors"
        if is_hf:
            if not (hf_directory / "config.json").is_file():
                raise FileNotFoundError(f"Hugging Face checkpoint requires {hf_directory / 'config.json'}")
            with (hf_directory / "config.json").open(encoding="utf-8") as handle:
                hf = json.load(handle)
            architecture = _hf_config(hf)
            weights = hf_directory / "model.safetensors" if weights.is_dir() else weights
        else:
            arch = cfg.get("arch", "vitl16").replace("dinov3_", "")
            shapes = {"vitl16": (1024, 24, 16)}
            if arch not in shapes:
                raise ValueError(f"Unsupported official checkpoint architecture {arch}")
            width, depth, heads = shapes[arch]
            architecture = dict(
                img_size=224, patch_size=16, embed_dim=width, depth=depth, num_heads=heads,
                ffn_ratio=4.0, layerscale_init=1e-5, norm_layer="layernormbf16", qkv_bias=True,
                ffn_bias=True, proj_bias=True, n_storage_tokens=4, mask_k_bias=True,
                pos_embed_rope_base=100.0, pos_embed_rope_normalize_coords="separate",
                pos_embed_rope_rescale_coords=2.0, pos_embed_rope_dtype="fp32",
            )
        if not weights.is_file():
            raise FileNotFoundError(f"Pretrained DINOv3 weights not found: {weights}; random fallback is disabled")
        requested_arch = cfg.get("arch", "auto").replace("dinov3_", "")
        known_widths = {"vitl16": 1024}
        if requested_arch not in ("auto", *known_widths):
            raise ValueError(f"Unsupported backbone architecture: {requested_arch}")
        if requested_arch in known_widths and architecture["embed_dim"] != known_widths[requested_arch]:
            raise ValueError(f"Requested {requested_arch} does not match checkpoint width {architecture['embed_dim']}")
        # Meta allocation avoids creating or initializing a second 1.2 GB ViT-L.
        # Every parameter and persistent buffer must be replaced by strict load.
        with torch.device("meta"):
            self.encoder = DinoVisionTransformer(**architecture)
        if is_hf:
            state = _convert_hf_weights(weights, hf, self.encoder)
        else:
            state = torch.load(weights, map_location="cpu", weights_only=True)
            for name in ("teacher", "model", "state_dict", "backbone"):
                if isinstance(state, dict) and name in state and isinstance(state[name], dict):
                    state = state[name]
            state = {key.removeprefix("module."): value for key, value in state.items()}
            if any(key.startswith("backbone.") for key in state):
                state = {key.removeprefix("backbone."): value for key, value in state.items() if key.startswith("backbone.")}
        self.encoder.load_state_dict(state, strict=True, assign=True)
        if any(value.is_meta for value in self.encoder.state_dict().values()):
            raise RuntimeError("Checkpoint did not initialize all encoder tensors")
        self.feature_dim = architecture["embed_dim"]
        self.patch_size = architecture["patch_size"]
        depth = architecture["depth"]
        self.layers = _validate_layers(cfg.get("layers", [depth // 4 - 1, depth // 2 - 1, 3 * depth // 4 - 1, depth - 1]), depth)
        self.weights_path = str(weights)
        self.encoder.requires_grad_(False)
        self._init_adapters(cfg, depth)
        self.eval()

    def train(self, mode: bool = True):
        # Parent model.train() enables only the optional task adapters. DINO's
        # original weights and positional augmentation always stay frozen/eval.
        super().train(mode if self.task_adapters else False)
        self.encoder.eval()
        self.task_adapters.train(mode)
        return self

    def forward(self, images: Tensor, masks: Tensor | None = None) -> Tensor:
        """Return adapted spatial tokens, preserving the original public API."""
        return self.forward_features(images, masks)["patch_tokens"]

    def forward_features(self, images: Tensor, masks: Tensor | None = None, adapt: bool = True) -> dict[str, Tensor]:
        """Return spatial and CLS features at each selected encoder layer.

        ``adapt=False`` reuses the same original DINO weights in a separate,
        entirely frozen pass. It bypasses adapters without changing their mode
        or latest regularization graph. No extra copy of DINO is instantiated.
        """
        _check_input(images, masks, self.patch_size)
        with torch.set_grad_enabled(torch.is_grad_enabled() and adapt):
            if adapt:
                self._reset_adapter_regularization()
            with torch.no_grad():
                tokens, (height, width) = self.encoder.prepare_tokens_with_masks(images, masks)
                rope = self.encoder.rope_embed(H=height, W=width)
            patches, classes = [], []
            # This checkout calls the independent norm cls_norm. norm_cls is
            # the equivalent name used by other official DINO implementations.
            cls_norm = getattr(self.encoder, "cls_norm", None)
            if cls_norm is None:
                cls_norm = getattr(self.encoder, "norm_cls", None)
            if cls_norm is None:
                cls_norm = self.encoder.norm
            for index, block in enumerate(self.encoder.blocks):
                tokens = self._run_frozen_block(block, tokens, rope)
                if adapt and str(index) in self.task_adapters:
                    tokens = self.task_adapters[str(index)](tokens)
                if index in self.layers:
                    # Registers remain in attention but never become spatial
                    # patches. CLS uses its own norm when the encoder has one.
                    spatial = tokens[:, 1 + self.encoder.n_storage_tokens:]
                    patches.append(self.encoder.norm(spatial))
                    classes.append(cls_norm(tokens[:, 0]))
                if index == self.layers[-1]:
                    break
            return {"patch_tokens": torch.stack(patches, dim=1), "class_tokens": torch.stack(classes, dim=1)}


class _TinyTransformerBlock(nn.TransformerEncoderLayer):
    """Use one attention path for both frozen and adapter-training tests."""

    def forward(self, tokens, mask=None):
        # batch_first=False prevents the inference-only fused MHA path from
        # introducing rounding differences in identity-adapter comparisons.
        return super().forward(tokens.transpose(0, 1), src_mask=mask).transpose(0, 1)


class TinyBackbone(_AdapterBackbone):
    """Deterministic small random encoder for tests, never research results."""

    def __init__(self, config: Mapping | None = None):
        super().__init__()
        cfg = dict(config or {})
        warnings.warn("TinyBackbone uses random test features; its metrics are smoke checks only.", UserWarning, stacklevel=2)
        self.patch_size = int(cfg.get("patch_size", 16))
        self.feature_dim = int(cfg.get("feature_dim", 32))
        depth = int(cfg.get("depth", 2))
        self.layers = _validate_layers(cfg.get("layers", list(range(depth))), depth)
        if self.feature_dim % 4:
            raise ValueError("TinyBackbone feature_dim must be divisible by 4")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(cfg.get("seed", 1729)))
            self.patch_embed = nn.Conv2d(3, self.feature_dim, self.patch_size, self.patch_size)
            self.mask_token = nn.Parameter(torch.zeros(1, 1, self.feature_dim))
            self.blocks = nn.ModuleList([
                _TinyTransformerBlock(self.feature_dim, 4, 2 * self.feature_dim, dropout=0, activation="gelu", batch_first=False)
                for _ in range(depth)
            ])
            self.norm = nn.LayerNorm(self.feature_dim)
        self.requires_grad_(False)
        self._init_adapters(cfg, depth)
        self.eval()

    def train(self, mode: bool = True):
        super().train(mode if self.task_adapters else False)
        self.patch_embed.eval()
        self.blocks.eval()
        self.norm.eval()
        self.task_adapters.train(mode)
        return self

    def forward(self, images: Tensor, masks: Tensor | None = None) -> Tensor:
        return self.forward_features(images, masks)["patch_tokens"]

    def forward_features(self, images: Tensor, masks: Tensor | None = None, adapt: bool = True) -> dict[str, Tensor]:
        """Test-only CLS surrogate: mean of normalized spatial patch tokens."""
        _check_input(images, masks, self.patch_size)
        with torch.set_grad_enabled(torch.is_grad_enabled() and adapt):
            if adapt:
                self._reset_adapter_regularization()
            with torch.no_grad():
                patches = self.patch_embed(images)
                height, width = patches.shape[-2:]
                tokens = patches.flatten(2).transpose(1, 2)
                if masks is not None:
                    tokens = torch.where(masks.unsqueeze(-1), self.mask_token.to(tokens), tokens)
                yy, xx = torch.meshgrid(torch.linspace(-1, 1, height, device=images.device),
                                        torch.linspace(-1, 1, width, device=images.device), indexing="ij")
                pos = torch.stack([yy.sin(), yy.cos(), xx.sin(), xx.cos()], dim=-1).reshape(1, -1, 4)
                tokens = tokens + pos.repeat(1, 1, self.feature_dim // 4).to(tokens)
            outputs = []
            for index, block in enumerate(self.blocks):
                tokens = self._run_frozen_block(block, tokens)
                if adapt and str(index) in self.task_adapters:
                    tokens = self.task_adapters[str(index)](tokens)
                if index in self.layers:
                    outputs.append(self.norm(tokens))
                if index == self.layers[-1]:
                    break
            patch_tokens = torch.stack(outputs, dim=1)
            return {"patch_tokens": patch_tokens, "class_tokens": patch_tokens.mean(dim=2)}


def build_backbone(config: Mapping) -> FrozenDINOv3 | TinyBackbone:
    """Build from the backbone section of the experiment configuration."""
    return TinyBackbone(config) if config.get("arch") == "tiny" else FrozenDINOv3(config)
