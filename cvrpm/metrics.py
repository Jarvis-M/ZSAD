"""Bounded-memory anomaly metrics with a fixed, dataset-wide score scale.

I-AUROC and I-AP (image average precision) are exact over known image labels.
P-AUROC and P-PRO use ``pixel_bins`` uniformly spaced score bins over [0, 1],
avoiding retention of millions of pixel scores. They are exact for the resulting
quantized scores; no per-image min/max normalization is applied. Increase the bin
count to reduce quantization ties. P-PRO denotes normalized area under PRO, not
PRO at one threshold: it equally weights 8-connected ground-truth regions and
integrates over FPR in [0, max_fpr], divided by max_fpr. The cutoff is linearly
interpolated, including when a single score tie crosses the cutoff.

Missing annotation is represented by ``pixel_valid=False``, never by a made-up
normal mask. Undefined metrics are returned as None, with explicit reasons.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score


def _numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _batch_maps(value: Any, batch_size: int, name: str) -> np.ndarray:
    array = _numpy(value)
    if array.ndim == 2 and batch_size == 1:
        array = array[None]
    elif array.ndim == 4 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim != 3 or array.shape[0] != batch_size:
        raise ValueError(f"{name} must have shape [N,H,W] or [N,1,H,W]")
    return array


def _partial_area(x: np.ndarray, y: np.ndarray, limit: float) -> float:
    """Trapezoid area ending exactly at limit; preserve vertical curve edges."""
    stop = int(np.searchsorted(x, limit, side="right"))
    clipped_x, clipped_y = x[:stop], y[:stop]
    if stop < len(x) and (not stop or clipped_x[-1] < limit):
        # x starts at zero and ends at one, so stop >= 1 for valid limits.
        left_x, right_x = x[stop - 1], x[stop]
        fraction = (limit - left_x) / (right_x - left_x)
        at_limit = y[stop - 1] + fraction * (y[stop] - y[stop - 1])
        clipped_x = np.append(clipped_x, limit)
        clipped_y = np.append(clipped_y, at_limit)
    return float(np.trapz(clipped_y, clipped_x) / limit)


class MetricAccumulator:
    """Streaming four-metric accumulator; scores must be finite and in [0, 1].

    ``update`` accepts NumPy arrays or torch tensors. Labels are 0 (normal),
    1 (anomalous), or -1/None (unavailable). Pixel masks are binary with positive
    values marking anomalies. ``pixel_valid`` is an annotation-availability flag
    for each image, independent of the image label. A known normal image may
    have a valid all-zero mask; an anomalous image without a mask must be invalid.
    ``compute`` is non-destructive and returns ``i_auroc``, ``i_ap``, ``p_auroc``
    and ``p_pro`` on the [0, 1] scale. I-AP needs a positive image label; its
    mathematically valid all-positive value of 1 carries an explanatory note.
    """

    def __init__(self, pixel_bins: int = 65536, max_fpr: float = 0.3) -> None:
        if isinstance(pixel_bins, bool) or int(pixel_bins) != pixel_bins or pixel_bins < 2:
            raise ValueError("pixel_bins must be an integer >= 2")
        if not 0 < max_fpr <= 1:
            raise ValueError("max_fpr must be in (0, 1]")
        self.pixel_bins = int(pixel_bins)
        self.max_fpr = float(max_fpr)
        self.reset()

    def reset(self) -> None:
        self._positive = np.zeros(self.pixel_bins, dtype=np.int64)
        self._negative = np.zeros(self.pixel_bins, dtype=np.int64)
        self._region_weight = np.zeros(self.pixel_bins, dtype=np.float64)
        self._image_scores: list[float] = []
        self._image_labels: list[int] = []
        self._images = 0
        self._pixel_images = 0
        self._regions = 0

    @staticmethod
    def _check_scores(scores: np.ndarray) -> None:
        if not np.isfinite(scores).all():
            raise ValueError("Anomaly scores must all be finite")
        if scores.size and (scores.min() < -1e-6 or scores.max() > 1 + 1e-6):
            raise ValueError("Anomaly scores must use a fixed [0,1] scale")

    def update(
        self,
        image_scores: Any,
        labels: Any,
        anomaly_maps: Any = None,
        masks: Any = None,
        pixel_valid: Any = None,
    ) -> None:
        image_scores = _numpy(image_scores).astype(np.float64).reshape(-1)
        label_array = _numpy(labels).reshape(-1)
        label_array = np.asarray([-1 if item is None else item for item in label_array])
        if len(image_scores) != len(label_array):
            raise ValueError("image_scores and labels must contain the same number of images")
        if not np.isin(label_array, [-1, 0, 1]).all():
            raise ValueError("Image labels must be -1, 0, 1, or None")
        self._check_scores(image_scores)
        batch_size = len(image_scores)
        if pixel_valid is None:
            valid = np.full(batch_size, anomaly_maps is not None and masks is not None)
        else:
            valid = _numpy(pixel_valid).astype(bool).reshape(-1)
            if len(valid) != batch_size:
                raise ValueError("pixel_valid must contain one annotation flag per image")
        if valid.any():
            if anomaly_maps is None or masks is None:
                raise ValueError("Pixel-valid images require both anomaly_maps and masks")
            maps = _batch_maps(anomaly_maps, batch_size, "anomaly_maps")
            mask_array = _batch_maps(masks, batch_size, "masks")
            if maps.shape != mask_array.shape:
                raise ValueError("anomaly_maps and masks must have identical shapes")
            self._check_scores(maps[valid])
            if not np.isfinite(mask_array[valid]).all():
                raise ValueError("Pixel masks must be finite")
        known = label_array != -1
        self._image_scores.extend(image_scores[known].tolist())
        self._image_labels.extend(label_array[known].astype(int).tolist())
        self._images += batch_size
        for index in np.flatnonzero(valid):
            foreground = mask_array[index] > 0
            bins = np.floor(np.clip(maps[index], 0, 1) * (self.pixel_bins - 1)).astype(np.int64)
            self._positive += np.bincount(bins[foreground], minlength=self.pixel_bins)
            self._negative += np.bincount(bins[~foreground], minlength=self.pixel_bins)
            components, count = ndimage.label(foreground, structure=np.ones((3, 3), dtype=bool))
            if count:
                sizes = np.bincount(components.ravel(), minlength=count + 1)
                # Summing reciprocal region sizes makes each whole region worth 1.
                weights = 1.0 / sizes[components[foreground]]
                self._region_weight += np.bincount(
                    bins[foreground], weights=weights, minlength=self.pixel_bins
                )
                self._regions += count
            self._pixel_images += 1

    def compute(self) -> dict[str, Any]:
        result: dict[str, Any] = dict(i_auroc=None, i_ap=None, p_auroc=None, p_pro=None)
        reasons: dict[str, str] = {}
        notes: dict[str, str] = {}
        positive_count, negative_count = int(self._positive.sum()), int(self._negative.sum())
        anomalous_images = self._image_labels.count(1)
        normal_images = self._image_labels.count(0)
        result["counts"] = dict(
            images=self._images,
            labeled_images=len(self._image_labels),
            anomalous_images=anomalous_images,
            normal_images=normal_images,
            pixel_annotated_images=self._pixel_images,
            anomalous_pixels=positive_count,
            normal_pixels=negative_count,
            anomaly_regions=self._regions,
        )
        result["metric_details"] = dict(
            ap_definition="image average precision, computed exactly from image scores and known image labels",
            pixel_bins=self.pixel_bins,
            pixel_score_quantization="floor(score * (pixel_bins - 1)) on fixed [0,1] scale",
            p_pro_definition="area under equal-region-weighted PRO, divided by max_fpr",
            p_pro_max_fpr=self.max_fpr,
            p_pro_connectivity=8,
        )
        if normal_images and anomalous_images:
            result["i_auroc"] = float(roc_auc_score(self._image_labels, self._image_scores))
        else:
            reasons["i_auroc"] = "Requires at least one normal and one anomalous labeled image"
        if anomalous_images:
            result["i_ap"] = float(average_precision_score(self._image_labels, self._image_scores))
            if not normal_images:
                # sklearn's threshold sum can produce 1 + one floating-point
                # ulp for a positive-only cohort. Its exact AP is one.
                result["i_ap"] = 1.0
                notes["i_ap"] = (
                    "All labeled images are anomalous; I-AP is mathematically 1 and does not measure "
                    "normal-versus-anomalous discrimination."
                )
        else:
            reasons["i_ap"] = "Requires at least one anomalous labeled image"
        tp = np.r_[0.0, np.cumsum(self._positive[::-1], dtype=np.float64)]
        fp = np.r_[0.0, np.cumsum(self._negative[::-1], dtype=np.float64)]
        if positive_count and negative_count:
            result["p_auroc"] = float(np.trapz(tp / positive_count, fp / negative_count))
        else:
            reasons["p_auroc"] = "Requires annotated anomalous and normal pixels"
        if self._regions and negative_count:
            pro = np.r_[0.0, np.cumsum(self._region_weight[::-1])] / self._regions
            result["p_pro"] = float(np.clip(_partial_area(fp / negative_count, pro, self.max_fpr), 0, 1))
        else:
            reasons["p_pro"] = "Requires at least one annotated anomaly region and normal pixels"
        result["skipped"] = reasons
        result["metric_notes"] = notes
        for name in ("i_auroc", "i_ap", "p_auroc", "p_pro"):
            value = result[name]
            if value is not None:
                if not -1e-12 <= value <= 1 + 1e-12:
                    raise ValueError(f"Computed metric is outside its mathematical range: {name}={value}")
                result[name] = float(np.clip(value, 0., 1.))
        return result
