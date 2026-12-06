"""Image AP semantics, missing annotation, score ties, and pixel streaming parity."""

import numpy as np
import pytest
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score

from cvrpm.metrics import MetricAccumulator


def test_perfect_prediction():
    masks = np.array([[[0, 0], [0, 0]], [[0, 1], [1, 0]]])
    metric = MetricAccumulator()
    metric.update([0, 1], [0, 1], masks.astype(float), masks, [True, True])
    result = metric.compute()
    assert all(result[name] == pytest.approx(1) for name in ["i_auroc", "i_ap", "p_auroc", "p_pro"])
    assert result["counts"]["anomaly_regions"] == 1  # 8-connectivity joins diagonal pixels.
    assert result["skipped"] == {}


def test_reverse_prediction():
    masks = np.array([[[0, 0], [0, 0]], [[0, 1], [1, 0]]])
    metric = MetricAccumulator()
    metric.update([1, 0], [0, 1], 1.0 - masks, masks, [True, True])
    result = metric.compute()
    assert result["i_auroc"] == 0
    assert result["i_ap"] == pytest.approx(.5)
    assert result["p_auroc"] == 0
    assert result["p_pro"] == 0


def test_constant_scores_interpolate_tie_at_cutoff():
    masks = np.array([[[0, 0], [1, 0]]])
    metric = MetricAccumulator()
    metric.update([0.5], [1], np.full(masks.shape, 0.5), masks, [True])
    result = metric.compute()
    assert result["i_auroc"] is None
    assert result["i_ap"] == 1
    assert "All labeled images are anomalous" in result["metric_notes"]["i_ap"]
    assert result["p_auroc"] == pytest.approx(0.5)
    # The tied region/background event yields the diagonal PRO/FPR curve.
    assert result["p_pro"] == pytest.approx(0.15)


def test_missing_masks_do_not_create_fake_normal_pixels():
    metric = MetricAccumulator()
    metric.update([0.1, 0.8, 0.4], [0, 1, -1], np.zeros((3, 2, 2)), np.zeros((3, 2, 2)), [True, False, False])
    result = metric.compute()
    assert result["i_auroc"] == 1
    assert result["i_ap"] == 1
    assert all(result[name] is None for name in ["p_auroc", "p_pro"])
    assert result["counts"]["normal_pixels"] == 4
    assert result["counts"]["pixel_annotated_images"] == 1
    assert result["counts"]["labeled_images"] == 2


def test_disconnected_regions_receive_equal_weight():
    mask = np.zeros((3, 5), dtype=np.uint8)
    mask[0, 0] = 1
    mask[1:, 3:] = 1
    scores = np.full(mask.shape, 0.5)
    scores[0, 0] = 1
    scores[1:, 3:] = 0
    metric = MetricAccumulator()
    metric.update([1], [1], scores, mask, [True])
    result = metric.compute()
    assert result["counts"]["anomaly_regions"] == 2
    assert result["p_auroc"] == pytest.approx(0.2)
    assert result["p_pro"] == pytest.approx(0.5)


def _reference_aupro(masks, scores, max_fpr):
    regions, normal = [], []
    for mask, score in zip(masks, scores):
        components, count = ndimage.label(mask, np.ones((3, 3)))
        normal.extend(score[~mask.astype(bool)].tolist())
        regions.extend(score[components == region] for region in range(1, count + 1))
    normal = np.array(normal)
    thresholds = np.r_[np.inf, np.unique(scores)[::-1]]
    fpr = np.array([np.mean(normal >= threshold) for threshold in thresholds])
    pro = np.array([np.mean([np.mean(region >= threshold) for region in regions]) for threshold in thresholds])
    cutoff = np.searchsorted(fpr, max_fpr, side="right")
    x, y = list(fpr[:cutoff]), list(pro[:cutoff])
    if x[-1] < max_fpr:
        ratio = (max_fpr - fpr[cutoff - 1]) / (fpr[cutoff] - fpr[cutoff - 1])
        x.append(max_fpr)
        y.append(pro[cutoff - 1] + ratio * (pro[cutoff] - pro[cutoff - 1]))
    return np.trapz(y, x) / max_fpr


def test_streaming_matches_independent_quantized_reference():
    rng = np.random.default_rng(12)
    masks = (rng.random((6, 12, 9)) > 0.8).astype(np.uint8)
    maps = rng.random(masks.shape)
    bins = 127
    quantized = np.floor(maps * (bins - 1)) / (bins - 1)
    scores = rng.random(6)
    labels = np.array([0, 1, 0, 1, 0, 1])
    metric = MetricAccumulator(pixel_bins=bins, max_fpr=0.3)
    for start in [0, 2, 4]:
        metric.update(scores[start:start + 2], labels[start:start + 2], maps[start:start + 2], masks[start:start + 2], [True, True])
    result = metric.compute()
    assert result["i_auroc"] == pytest.approx(roc_auc_score(labels, scores))
    assert result["i_ap"] == pytest.approx(average_precision_score(labels, scores))
    assert result["p_auroc"] == pytest.approx(roc_auc_score(masks.ravel(), quantized.ravel()))
    assert result["p_pro"] == pytest.approx(_reference_aupro(masks, quantized, 0.3))
    assert metric.compute() == result
    metric.reset()
    assert metric.compute()["counts"]["images"] == 0


def test_torch_and_singleton_channel_inputs():
    import torch

    metric = MetricAccumulator()
    mask = torch.tensor([[[[0, 1], [0, 1]]]])
    metric.update(torch.tensor([0.9]), torch.tensor([1]), mask.float(), mask, torch.tensor([True]))
    assert metric.compute()["p_auroc"] == 1


def test_empty_and_no_background():
    metric = MetricAccumulator()
    assert all(metric.compute()[name] is None for name in ["i_auroc", "i_ap", "p_auroc", "p_pro"])
    metric.update([0.8], [1], np.ones((1, 2, 2)), np.ones((1, 2, 2)), [True])
    result = metric.compute()
    assert result["i_ap"] == 1
    assert result["p_auroc"] is None
    assert result["p_pro"] is None


def test_image_ap_is_not_pixel_ap_or_a_pixel_binned_metric():
    # Image ranking is wrong, while all annotated pixels are ranked perfectly.
    # The two AP definitions must not silently share the same result key/value.
    masks = np.array([[[0, 0], [0, 0]], [[0, 1], [1, 0]]])
    metric = MetricAccumulator(pixel_bins=2)
    metric.update([.500001, .5], [0, 1], masks.astype(float), masks, [True, True])
    result = metric.compute()
    assert result["i_ap"] == pytest.approx(.5)
    assert average_precision_score(masks.ravel(), masks.ravel()) == 1
    assert result["p_auroc"] == 1
    assert result["metric_details"]["ap_definition"].startswith("image average precision")
    assert all(key not in result for key in ["ap", "pixel_ap", "image_auroc", "pixel_auroc", "aupro"])


def test_image_ap_needs_no_pixel_mask_and_excludes_unknown_image_labels():
    scores = np.array([.8, .7, 1., .2, .1])
    labels = [0, 1, None, 1, -1]
    metric = MetricAccumulator()
    metric.update(scores, labels)
    result = metric.compute()
    known = [0, 1, 3]
    assert result["i_ap"] == pytest.approx(average_precision_score([0, 1, 1], scores[known]))
    assert result["i_auroc"] == pytest.approx(roc_auc_score([0, 1, 1], scores[known]))
    assert result["counts"]["labeled_images"] == 3
    assert result["counts"]["normal_images"] == 1
    assert result["counts"]["anomalous_images"] == 2
    assert result["p_auroc"] is None and result["p_pro"] is None


def test_positive_only_image_ap_is_explicitly_not_discrimination():
    metric = MetricAccumulator()
    metric.update([.01, .9, .2], [1, 1, 1])
    result = metric.compute()
    assert result["i_ap"] == 1
    assert result["i_auroc"] is None
    assert "does not measure" in result["metric_notes"]["i_ap"]
    assert "i_ap" not in result["skipped"]


def test_negative_only_and_unknown_labels_do_not_report_spurious_image_ap():
    metric = MetricAccumulator()
    metric.update([.01, .9, .2], [0, None, -1])
    result = metric.compute()
    assert result["i_ap"] is None and result["i_auroc"] is None
    assert result["skipped"]["i_ap"] == "Requires at least one anomalous labeled image"
    assert result["metric_notes"] == {}


def test_tied_image_ap_matches_positive_prevalence():
    metric = MetricAccumulator()
    labels = [0, 0, 1, 0, 1]
    metric.update([.5] * len(labels), labels)
    result = metric.compute()
    assert result["i_ap"] == pytest.approx(2 / 5)
    assert result["i_auroc"] == pytest.approx(.5)


@pytest.mark.parametrize("kwargs", [{"pixel_bins": 1}, {"pixel_bins": 3.5}, {"max_fpr": 0}, {"max_fpr": 2}])
def test_configuration_validation(kwargs):
    with pytest.raises(ValueError):
        MetricAccumulator(**kwargs)


@pytest.mark.parametrize("scores", [[float("nan")], [1.2], [-0.2]])
def test_invalid_scores_raise(scores):
    with pytest.raises(ValueError):
        MetricAccumulator().update(scores, [1])
def test_large_positive_only_cohort_ap_is_exactly_one_despite_threshold_roundoff():
    scores = np.arange(379, dtype=np.float64) % 37 / 37
    accumulator = MetricAccumulator()
    accumulator.update(scores, np.ones(379, dtype=np.int64))
    result = accumulator.compute()
    assert result["i_ap"] == 1.0
    assert result["i_auroc"] is None
    assert "i_ap" in result["metric_notes"]
