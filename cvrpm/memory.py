"""Fixed source feature memories with smooth, optional corrections of head scores."""
from __future__ import annotations

import math
import copy
from numbers import Integral, Real
import torch

from .descriptors import validate_descriptor_schema


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _nonnegative_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _matrix(value, name):
    if not isinstance(value, torch.Tensor) or value.ndim != 2 or value.shape[1] < 1:
        raise ValueError(f"{name} must be a two-dimensional feature tensor")
    if not value.is_floating_point() or not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain finite floating-point features")
    return value


def _ids(value, length, name, device=None):
    if not isinstance(value, torch.Tensor) or value.ndim != 1 or len(value) != length:
        raise ValueError(f"{name} must contain one integer ID per feature vector")
    if value.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError(f"{name} must contain integer IDs")
    if device is not None and value.device != device:
        raise ValueError(f"{name} must be on the feature device")
    return value


def _copy_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _copy_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy_cpu(v) for v in value]
    return copy.deepcopy(value)


def _knn_chunk(queries, prototypes, k, query_ids=None, prototype_ids=None):
    """Unchecked small retrieval kernel; public callers validate tensors once."""
    distance = torch.cdist(queries.float(), prototypes.float())
    if query_ids is not None:
        distance = distance.masked_fill(query_ids[:, None] == prototype_ids[None, :], float("inf"))
    nearest = distance.topk(min(k, len(prototypes)), dim=-1, largest=False).values
    finite = torch.isfinite(nearest)
    count = finite.sum(-1)
    mean = nearest.masked_fill(~finite, 0).sum(-1) / count.clamp_min(1)
    return mean.masked_fill(count == 0, float("inf"))


def knn_distance(queries, prototypes, k=3, query_ids=None, prototype_ids=None, chunk_size=512):
    """Mean kNN distance, excluding ALL same-image keys when IDs are supplied.

    Fewer than k finite neighbors are averaged over their actual count. Queries
    without eligible neighbors return inf so source calibration can omit them.
    """
    _matrix(queries, "queries")
    _matrix(prototypes, "prototypes")
    _positive_int(k, "k")
    _positive_int(chunk_size, "chunk_size")
    if not len(prototypes):
        raise ValueError("An empty prototype bank cannot be queried")
    if queries.shape[1] != prototypes.shape[1] or queries.device != prototypes.device:
        raise ValueError("Query and prototype feature dimensions/devices must match")
    if (query_ids is None) != (prototype_ids is None):
        raise ValueError("query_ids and prototype_ids must be provided together")
    if query_ids is not None:
        _ids(query_ids, len(queries), "query_ids", queries.device)
        _ids(prototype_ids, len(prototypes), "prototype_ids", prototypes.device)
    if not len(queries):
        return queries.sum(-1).float()
    distances = []
    for start in range(0, len(queries), chunk_size):
        q = queries[start:start + chunk_size].float()
        ids = query_ids[start:start + chunk_size] if query_ids is not None else None
        distances.append(_knn_chunk(q, prototypes, k, ids, prototype_ids))
    return torch.cat(distances)


@torch.no_grad()
def balanced_coreset(features, categories, size, candidate_limit, generator):
    """CPU indices balanced by category, then farthest-first in random 32-D.

    Scarce-category unused quotas are redistributed, preserving bank size.
    """
    _matrix(features, "features")
    _ids(categories, len(features), "categories")
    size = min(_positive_int(size, "size"), len(features))
    _positive_int(candidate_limit, "candidate_limit")
    if not len(features):
        raise ValueError("Cannot select from an empty feature cache")
    categories = categories.detach().cpu()
    unique, counts = categories.unique(sorted=True, return_counts=True)
    if size < len(unique):
        raise ValueError("bank_size must be at least the number of source categories")
    quotas = torch.zeros_like(counts)
    remaining = size
    while remaining:
        for index in range(len(unique)):
            if quotas[index] < counts[index]:
                quotas[index] += 1
                remaining -= 1
                if remaining == 0:
                    break
    chosen = []
    for cat, quota_tensor in zip(unique, quotas):
        quota = int(quota_tensor)
        indexes = (categories == cat).nonzero().flatten()
        candidates = indexes[torch.randperm(len(indexes), generator=generator)[:max(quota, candidate_limit)]]
        x = features[candidates.to(features.device)].float().cpu()
        if len(x) <= quota:
            selected = torch.arange(len(x))
        else:
            projection = torch.randn(x.shape[-1], min(32, x.shape[-1]), generator=generator) / math.sqrt(min(32, x.shape[-1]))
            reduced = x @ projection
            selected = torch.empty(quota, dtype=torch.long)
            nearest = torch.full((len(x),), float("inf"))
            current = int(torch.randint(len(x), (1,), generator=generator))
            for j in range(quota):
                selected[j] = current
                nearest = torch.minimum(nearest, (reduced - reduced[current]).square().sum(-1))
                nearest[selected[:j + 1]] = -1
                current = int(nearest.argmax())
        chosen.append(candidates[selected])
    return torch.cat(chosen)


def _query_quotas(groups, budget):
    """Equal source category/label query budgets, redistributing scarce groups."""
    quotas = [0] * len(groups)
    remaining = min(budget, sum(len(group) for group in groups))
    while remaining:
        for index, group in enumerate(groups):
            if quotas[index] < len(group):
                quotas[index] += 1
                remaining -= 1
                if remaining == 0:
                    break
    return quotas


def _routed_calibration(state, embeddings, labels, image_ids, categories, options, generator, device):
    """Category-conditional source LOO margins and support radii.

    A category without both labels and valid other-image neighbors stays
    explicitly unsupported. No global anomaly bank fills that evidence gap.
    """
    category_ids = sorted(set(state["normal_categories"].tolist()) | set(state["anomaly_categories"].tolist()))
    groups = [((categories == category) & (labels == label)).nonzero().flatten()
              for category in category_ids for label in (0, 1)]
    quotas = _query_quotas(groups, options["calibration_samples"])
    stats = []
    for position, category in enumerate(category_ids):
        normal_indexes = (state["normal_categories"] == category).nonzero().flatten()
        anomaly_indexes = (state["anomaly_categories"] == category).nonzero().flatten()
        record = {
            "category": category, "supported": False, "source_quality": 0.,
            "normal_count": len(normal_indexes), "anomaly_count": len(anomaly_indexes),
            "normal_image_count": int(state["normal_ids"][normal_indexes].unique().numel()),
            "anomaly_image_count": int(state["anomaly_ids"][anomaly_indexes].unique().numel()),
            "source_normal_count": len(groups[position * 2]), "source_anomaly_count": len(groups[position * 2 + 1]),
            "normal_queries": 0, "anomaly_queries": 0, "query_samples_considered": 0,
            "margin_center": 0., "margin_scale": 1., "normal_radius": 1., "anomaly_radius": 1.,
            "source_only": True, "exclude_same_image": True, "reason": "missing_class_bank",
        }
        if len(normal_indexes) and len(anomaly_indexes):
            normal = state["normal"][normal_indexes].to(device)
            anomaly = state["anomaly"][anomaly_indexes].to(device)
            normal_ids = state["normal_ids"][normal_indexes].to(device)
            anomaly_ids = state["anomaly_ids"][anomaly_indexes].to(device)
            by_label = []
            for label in (0, 1):
                indexes = groups[position * 2 + label]
                take_count = quotas[position * 2 + label]
                dn_parts, da_parts = [], []
                if take_count:
                    indexes = indexes[torch.randperm(len(indexes), generator=generator)]
                    for take in indexes.split(options["query_chunk_size"]):
                        queries, ids = embeddings[take].to(device), image_ids[take].to(device)
                        dn = _knn_chunk(queries, normal, state["knn"], ids, normal_ids)
                        da = _knn_chunk(queries, anomaly, state["knn"], ids, anomaly_ids)
                        valid = torch.isfinite(dn) & torch.isfinite(da)
                        record["query_samples_considered"] += len(take)
                        if valid.any():
                            dn_parts.append(dn[valid][:take_count].cpu())
                            da_parts.append(da[valid][:take_count].cpu())
                            take_count -= min(int(valid.sum()), take_count)
                        if not take_count:
                            break
                by_label.append((torch.cat(dn_parts), torch.cat(da_parts)) if dn_parts else None)
            record["normal_queries"] = len(by_label[0][0]) if by_label[0] is not None else 0
            record["anomaly_queries"] = len(by_label[1][0]) if by_label[1] is not None else 0
            record["reason"] = "insufficient_cross_image_calibration"
            if all(values is not None for values in by_label):
                dn_normal, da_normal = by_label[0]
                dn_anomaly, da_anomaly = by_label[1]
                delta_normal, delta_anomaly = dn_normal - da_normal, dn_anomaly - da_anomaly
                median_normal, median_anomaly = delta_normal.median(), delta_anomaly.median()
                center = (median_normal + median_anomaly) / 2
                margin = torch.cat((delta_normal, delta_anomaly))
                scale = max(float(torch.quantile((margin - center).abs(), .75)), 1e-3)
                contrast = max(float(median_anomaly - median_normal), 0.)
                mad = float((delta_normal - median_normal).abs().median() + (delta_anomaly - median_anomaly).abs().median())
                quality = contrast / (contrast + mad + 1e-6)
                record.update(margin_center=float(center), margin_scale=scale,
                              normal_radius=max(float(torch.quantile(dn_normal, .95)), 1e-3),
                              anomaly_radius=max(float(torch.quantile(da_anomaly, .95)), 1e-3),
                              source_quality=quality, supported=quality > 0,
                              reason="ok" if quality > 0 else "nonseparating_source_margins")
        stats.append(record)
    state["category_calibration"] = stats
    state["source_category_ids"] = category_ids
    state["calibration"] = {
        "samples": sum(row["normal_queries"] + row["anomaly_queries"] for row in stats),
        "query_samples_considered": sum(row["query_samples_considered"] for row in stats),
        "category_count": len(stats), "supported_categories": sum(row["supported"] for row in stats),
        "source_only": True, "exclude_same_image": True,
    }


def _validate_routed_state(state):
    """Check all category evidence against the saved prototype provenance."""
    if state.get("strategy") != "routed":
        raise ValueError("Version-3 memory must declare strategy='routed'")
    _positive_int(state.get("route_topk"), "route_topk")
    _positive_int(state.get("query_chunk_size"), "query_chunk_size")
    if not isinstance(state.get("source"), str) or not state["source"]:
        raise ValueError("Routed memory requires its source-training provenance")
    for name in ("normal", "anomaly"):
        _ids(state.get(name + "_categories"), len(state[name]), name + "_categories")
    expected = sorted(set(state["normal_categories"].tolist()) | set(state["anomaly_categories"].tolist()))
    if state.get("source_category_ids") != expected:
        raise ValueError("Routed source category IDs differ from prototype categories")
    stats = state.get("category_calibration")
    if not isinstance(stats, list) or len(stats) != len(expected):
        raise ValueError("Routed memory needs one calibration record per source category")
    observed = []
    for record in stats:
        if not isinstance(record, dict) or isinstance(record.get("category"), bool) or not isinstance(record.get("category"), Integral):
            raise ValueError("Category calibration must identify an integer source category")
        category = int(record["category"])
        observed.append(category)
        if not isinstance(record.get("supported"), bool):
            raise ValueError("Category support must be an explicit boolean")
        for name in ("normal", "anomaly"):
            _nonnegative_int(record.get(name + "_count"), "category prototype count")
            _nonnegative_int(record.get(name + "_image_count"), "category source-image count")
            indexes = state[name + "_categories"] == category
            if record.get(name + "_count") != int(indexes.sum()):
                raise ValueError("Category prototype counts do not match the saved banks")
            if record.get(name + "_image_count") != int(state[name + "_ids"][indexes].unique().numel()):
                raise ValueError("Category image identities do not match saved prototype provenance")
            _nonnegative_int(record.get("source_" + name + "_count"), "source category label count")
            if record["source_" + name + "_count"] < record[name + "_count"]:
                raise ValueError("Prototype counts exceed source category label counts")
            _nonnegative_int(record.get(name + "_queries"), "category calibration queries")
            if record[name + "_queries"] > record["source_" + name + "_count"]:
                raise ValueError("Calibration query counts exceed source category counts")
        _nonnegative_int(record.get("query_samples_considered"), "category queries considered")
        if record["query_samples_considered"] < record["normal_queries"] + record["anomaly_queries"]:
            raise ValueError("Category calibration provenance has inconsistent query counts")
        if record["query_samples_considered"] > record["source_normal_count"] + record["source_anomaly_count"]:
            raise ValueError("Category calibration considered more queries than source samples")
        for name in ("margin_center", "margin_scale", "normal_radius", "anomaly_radius", "source_quality"):
            value = record.get(name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"Category calibration {name} must be finite")
            if name in ("margin_scale", "normal_radius", "anomaly_radius") and value <= 0:
                raise ValueError(f"Category calibration {name} must be positive")
        quality = record["source_quality"]
        if not 0 <= quality <= 1 or (not record["supported"] and quality != 0):
            raise ValueError("Unsupported source categories must have zero reliability quality")
        if record["supported"] and (quality <= 0 or any(record[name] < 1 for name in (
                "normal_count", "anomaly_count", "normal_queries", "anomaly_queries"))):
            raise ValueError("Supported source categories need both classes and cross-image calibration")
        if record.get("source_only") is not True or record.get("exclude_same_image") is not True:
            raise ValueError("Category calibration must be source-only with same-image exclusion")
    if sorted(observed) != expected:
        raise ValueError("Category calibration IDs are missing, duplicated, or not in the source banks")
    summary = state["calibration"]
    for name in ("samples", "query_samples_considered", "category_count", "supported_categories"):
        _nonnegative_int(summary.get(name), "routed calibration " + name)
    if summary.get("samples") != sum(row["normal_queries"] + row["anomaly_queries"] for row in stats):
        raise ValueError("Category calibration sample totals are inconsistent")
    if summary.get("query_samples_considered") != sum(row["query_samples_considered"] for row in stats):
        raise ValueError("Category calibration query provenance totals are inconsistent")
    if summary.get("category_count") != len(stats) or summary.get("supported_categories") != sum(row["supported"] for row in stats):
        raise ValueError("Category calibration support totals are inconsistent")


class DualMemory:
    """Source-only fused-feature memory; inference never updates its state."""

    def __init__(self, state, device="cpu"):
        if not isinstance(state, dict) or state.get("memory_version") not in (2, 3):
            raise ValueError("Incompatible legacy residual memory: CV-RPM requires a version-2 global or version-3 routed feature memory; retrain the model")
        version = state["memory_version"]
        if state.get("train_only") is not True:
            raise ValueError("Memory provenance must identify source-training data only")
        _positive_int(state.get("knn"), "knn")
        normal = _matrix(state.get("normal"), "normal bank")
        anomaly = _matrix(state.get("anomaly"), "anomaly bank")
        if not len(normal) or not len(anomaly):
            raise ValueError("Both normal and anomaly feature memories must be nonempty")
        if normal.shape[1] != anomaly.shape[1] or state.get("feature_dim") != normal.shape[1]:
            raise ValueError("Memory banks must use one consistent fused-feature dimension")
        if "descriptor_schema" in state:
            validate_descriptor_schema(state["descriptor_schema"], normal.shape[1])
        for name, values in (("normal", normal), ("anomaly", anomaly)):
            _ids(state.get(name + "_ids"), len(values), name + "_ids")
            if name + "_categories" in state:
                _ids(state[name + "_categories"], len(values), name + "_categories")
        calibration = state.get("calibration")
        if not isinstance(calibration, dict):
            raise ValueError("Source-only memory calibration is missing")
        if version == 2:
            for name in ("tau_m", "tau_c"):
                value = calibration.get(name)
                if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Memory calibration {name} must be finite and positive")
        if calibration.get("source_only") is not True or calibration.get("exclude_same_image") is not True:
            raise ValueError("Calibration must use only source samples and exclude same-image prototypes")
        if version == 2:
            _positive_int(calibration.get("samples"), "calibration samples")
        else:
            _nonnegative_int(calibration.get("samples"), "calibration samples")
            _validate_routed_state(state)
        self.state = _copy_cpu(state)
        self.device = torch.device(device)
        self.normal = self.state["normal"].to(device=self.device, dtype=torch.float32).clone()
        self.anomaly = self.state["anomaly"].to(device=self.device, dtype=torch.float32).clone()
        # Canonicalize a generic "cuda" request to its actual device (cuda:0,
        # cuda:1, ...), otherwise valid GPU embeddings compare unequal below.
        self.device = self.normal.device
        self.calibration = copy.deepcopy(self.state["calibration"])
        self.feature_dim = int(state["feature_dim"])
        self.knn = int(state["knn"])
        self.memory_version = version
        self.strategy = "routed" if version == 3 else "global"
        if version == 3:
            self.route_topk = state["route_topk"]
            self.query_chunk_size = state["query_chunk_size"]
            stats = {int(row["category"]): row for row in self.state["category_calibration"]}
            normal_categories = self.state["normal_categories"].to(self.device)
            anomaly_categories = self.state["anomaly_categories"].to(self.device)
            self.routes = []
            for category in self.state["source_category_ids"]:
                indexes = normal_categories == category
                if indexes.any():
                    self.routes.append({"category": category, "normal": self.normal[indexes].clone(),
                                        "anomaly": self.anomaly[anomaly_categories == category].clone(),
                                        **stats[category]})
            for name in ("margin_center", "margin_scale", "normal_radius", "anomaly_radius", "source_quality"):
                setattr(self, "route_" + name, torch.tensor([row[name] for row in self.routes],
                                                           device=self.device, dtype=torch.float32))
            self.route_supported = torch.tensor([row["supported"] for row in self.routes], device=self.device, dtype=torch.bool)

    @classmethod
    @torch.no_grad()
    def build(cls, model, cache, options, device, seed=42):
        """Build from source-training features extracted after best-head reload.

        model is retained in the engine-facing signature; cached embeddings are
        already in the final learned space and must not be reprojected again.
        """
        del model
        if not isinstance(cache, dict):
            raise ValueError("A source-training feature cache is required")
        embeddings = _matrix(cache.get("embeddings"), "cache embeddings").detach().float().cpu()
        if not len(embeddings):
            raise ValueError("The source-training feature cache is empty")
        labels = _ids(cache.get("labels"), len(embeddings), "cache labels").detach().long().cpu()
        image_ids = _ids(cache.get("image_ids"), len(embeddings), "cache image_ids").detach().long().cpu()
        categories = _ids(cache.get("categories"), len(embeddings), "cache categories").detach().long().cpu()
        if not ((labels == 0) | (labels == 1)).all():
            raise ValueError("Source feature-cache labels must be binary normal/anomaly labels")
        opts = {name: _positive_int(options.get(name), name) for name in (
            "bank_size", "knn", "coreset_candidates_per_category", "calibration_samples")}
        strategy = options.get("strategy", "global")
        if strategy not in ("global", "routed"):
            raise ValueError("Memory strategy must be global or routed")
        if strategy == "routed":
            opts["query_chunk_size"] = _positive_int(options.get("query_chunk_size", 256), "query_chunk_size")
            opts["route_topk"] = _positive_int(options.get("route_topk", 2), "route_topk")
        generator = torch.Generator().manual_seed(seed)
        state = {"memory_version": 2, "train_only": True,
                 "source": cache.get("source", "source-training feature cache"),
                 "feature_dim": embeddings.shape[1], "knn": opts["knn"]}
        if "descriptor_schema" in cache:
            validate_descriptor_schema(cache["descriptor_schema"], embeddings.shape[1])
            state["descriptor_schema"] = _copy_cpu(cache["descriptor_schema"])
        for label, name in ((0, "normal"), (1, "anomaly")):
            indexes = (labels == label).nonzero().flatten()
            if not len(indexes):
                raise ValueError(f"No eligible {name} patches in source TRAIN; check labels, real masks, and coverage thresholds")
            selected = balanced_coreset(embeddings[indexes], categories[indexes], opts["bank_size"],
                                        opts["coreset_candidates_per_category"], generator)
            selected = indexes[selected]
            state[name] = embeddings[selected]
            state[name + "_ids"] = image_ids[selected]
            state[name + "_categories"] = categories[selected]
        if strategy == "routed":
            state.update(memory_version=3, strategy="routed", query_chunk_size=opts["query_chunk_size"],
                         route_topk=opts["route_topk"])
            _routed_calibration(state, embeddings, labels, image_ids, categories, opts, generator, device)
            return cls(state, device)
        # Search a deterministic source permutation until enough valid queries
        # are found; tiny samples must not accidentally retain a self-match.
        indexes = torch.randperm(len(embeddings), generator=generator)
        banks = {name: state[name].to(device) for name in ("normal", "anomaly")}
        bank_ids = {name: state[name + "_ids"].to(device) for name in ("normal", "anomaly")}
        distances_n, distances_a = [], []
        remaining, considered = opts["calibration_samples"], 0
        for take in indexes.split(min(512, opts["calibration_samples"])):
            q, ids = embeddings[take].to(device), image_ids[take].to(device)
            dn = knn_distance(q, banks["normal"], opts["knn"], ids, bank_ids["normal"])
            da = knn_distance(q, banks["anomaly"], opts["knn"], ids, bank_ids["anomaly"])
            valid = torch.isfinite(dn) & torch.isfinite(da)
            considered += len(take)
            if valid.any():
                distances_n.append(dn[valid][:remaining].cpu())
                distances_a.append(da[valid][:remaining].cpu())
                remaining -= min(int(valid.sum()), remaining)
            if remaining == 0:
                break
        if not distances_n:
            raise ValueError("No valid cross-image source calibration queries; provide source patches from multiple normal and anomalous images")
        dn, da = torch.cat(distances_n), torch.cat(distances_a)
        state["calibration"] = {
            "tau_m": max(float((dn - da).abs().median()), 1e-3),
            "tau_c": max(float(torch.quantile(torch.minimum(dn, da), .9)), 1e-3),
            "samples": len(dn), "query_samples_considered": considered,
            "source_only": True, "exclude_same_image": True,
        }
        return cls(state, device)

    def validate_query_schema(self, schema):
        """Reject same-dimensional queries from a different descriptor space.

        Absence remains valid for old v2/v3 memories. A schema-bearing space
        must match in full, including fixed projection and layer identities.
        """
        expected = self.state.get("descriptor_schema")
        if expected is None and schema is None:
            return
        if expected is None or schema is None:
            raise ValueError("Memory/query descriptor_schema is missing or incompatible")
        validate_descriptor_schema(schema, self.feature_dim)
        if schema != expected:
            raise ValueError("Memory/query descriptor_schema mismatch: feature spaces differ")

    def _routed_score(self, queries, head, fusion, blend):
        """Same-class evidence, normalized before combining nearest normal routes."""
        scores, reliabilities = [], []
        topk = min(self.route_topk, len(self.routes))
        for start in range(0, len(queries), self.query_chunk_size):
            query = queries[start:start + self.query_chunk_size]
            head_chunk = head[start:start + self.query_chunk_size]
            normal_distances, anomaly_distances = [], []
            # Each temporary distance matrix is at most chunk x one category's
            # prototypes. Validate once outside this kernel, not per CUDA call.
            for route in self.routes:
                normal_distances.append(_knn_chunk(query, route["normal"], self.knn))
                anomaly_distances.append(_knn_chunk(query, route["anomaly"], self.knn)
                                         if route["supported"] else torch.zeros(len(query), device=self.device))
            dn_all, da_all = torch.stack(normal_distances, -1), torch.stack(anomaly_distances, -1)
            if not torch.isfinite(dn_all).all() or not torch.isfinite(da_all).all():
                raise FloatingPointError("Non-finite routed feature-memory distances; check embedding scale")
            dn, routes = dn_all.topk(topk, dim=-1, largest=False)
            da = da_all.gather(-1, routes)
            valid = self.route_supported[routes]
            weights = dn.clamp_min(1e-6).reciprocal()
            weights = weights / weights.sum(-1, keepdim=True)
            margin = (dn - da - self.route_margin_center[routes]) / self.route_margin_scale[routes]
            memory = .5 + torch.atan(margin) / math.pi
            memory = torch.where(valid, memory, .5)
            normal_support = torch.exp(-torch.relu(dn / self.route_normal_radius[routes] - 1).square())
            anomaly_support = torch.exp(-torch.relu(da / self.route_anomaly_radius[routes] - 1).square())
            reliability = self.route_source_quality[routes] * normal_support * valid
            if fusion == "memory":
                effective = weights * valid
                count = effective.sum(-1)
                score = (effective * memory).sum(-1) / count.clamp_min(1e-12)
                scores.append(torch.where(count > 0, score, .5))
                reliabilities.append((weights * reliability).sum(-1))
            else:
                # Raising a head prediction requires support from BOTH banks.
                # Lowering it needs only normal-bank support. Unsupported route
                # weight stays unused, rather than moving to a farther class.
                reliability = reliability * torch.where(memory > head_chunk[:, None], anomaly_support, 1.)
                correction = (weights * reliability * (memory - head_chunk[:, None])).sum(-1)
                scores.append(head_chunk + blend * correction)
                reliabilities.append((weights * reliability).sum(-1))
        return torch.cat(scores), torch.cat(reliabilities)

    @torch.no_grad()
    def score(self, embeddings, head_scores, fusion="hybrid", blend=.25):
        """Return score and source coverage, both [B,1,H,W].

        Hybrid is a bounded correction of learned head scores. It uses
        smooth source coverage and leaves uncovered target predictions intact.
        """
        if fusion not in ("head", "memory", "hybrid"):
            raise ValueError(f"Unknown fusion: {fusion}; expected head, memory, or hybrid")
        if isinstance(blend, bool) or not isinstance(blend, Real) or not math.isfinite(blend) or not 0 <= blend <= 1:
            raise ValueError("Memory blend must be finite and in [0,1]")
        if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 4 or embeddings.shape[1] != self.feature_dim:
            raise ValueError(f"embeddings must have shape [B,{self.feature_dim},H,W]")
        if not embeddings.is_floating_point() or not torch.isfinite(embeddings).all():
            raise ValueError("Inference embeddings must contain finite floating-point features")
        expected = (embeddings.shape[0], 1, *embeddings.shape[2:])
        if not isinstance(head_scores, torch.Tensor) or head_scores.shape != expected or min(expected) < 1:
            raise ValueError("head_scores must have shape [B,1,H,W] matching the embedding grid")
        if not head_scores.is_floating_point() or not torch.isfinite(head_scores).all():
            raise ValueError("Head anomaly scores must be finite floating-point scores")
        if head_scores.min() < 0 or head_scores.max() > 1:
            raise ValueError("Head anomaly scores must lie in [0,1]")
        if embeddings.device != self.device or head_scores.device != self.device:
            raise ValueError("Memory, embeddings, and head scores must be on the same device")
        head = head_scores.detach().float()
        if fusion == "head":
            return head, torch.zeros_like(head)
        q = embeddings.permute(0, 2, 3, 1).reshape(-1, self.feature_dim).float()
        if self.memory_version == 3:
            scores, coverage = self._routed_score(q, head.reshape(-1), fusion, float(blend))
            return scores.reshape(expected), coverage.reshape(expected)
        dn = knn_distance(q, self.normal, self.knn)
        da = knn_distance(q, self.anomaly, self.knn)
        if not torch.isfinite(dn).all() or not torch.isfinite(da).all():
            raise FloatingPointError("Non-finite feature-memory distances; check embedding scale")
        memory = torch.sigmoid((dn - da) / self.calibration["tau_m"]).reshape(expected)
        coverage = torch.exp(-torch.minimum(dn, da) / self.calibration["tau_c"]).reshape(expected)
        if fusion == "memory":
            return memory, coverage
        return head + float(blend) * coverage * (memory - head), coverage
