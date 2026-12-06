"""Audit explicit TEST partitions and annotation availability, without model scores."""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cvrpm.data import Sample, discover_datasets, evaluation_split, visa_split


def summarize(samples: list[Sample]) -> dict:
    labels = Counter(sample.label for sample in samples)
    positive_masks = sum(sample.label == 1 and sample.mask_path is not None for sample in samples)
    unknown_label_masks = sum(sample.label is None and sample.mask_path is not None for sample in samples)
    pixel_possible = bool(positive_masks or unknown_label_masks)
    image_auroc = bool(labels[0] and labels[1])
    pixel_reason = (
        "Anomaly masks exist; positive/background pixels and regions are checked after resizing during evaluation."
        if pixel_possible else "No annotated anomalies; normal-only zero masks cannot provide pixel metrics."
    )
    return {
        "images": len(samples), "normal": labels[0], "anomaly": labels[1], "unknown_label": labels[None],
        "explicit_masks": sum(s.mask_path is not None for s in samples),
        "annotated_anomaly_images": positive_masks,
        "implicit_normal_zero_masks": sum(s.label == 0 and s.mask_path is None for s in samples),
        "anomaly_without_mask": sum(s.label == 1 and s.mask_path is None for s in samples),
        "pixel_valid_images": sum(s.pixel_valid for s in samples),
        "splits": dict(sorted(Counter(s.split for s in samples).items())),
        "metric_potential": {
            "I-AUROC": {"status": "available" if image_auroc else "unavailable",
                        "reason": "Normal and anomalous labels exist." if image_auroc else "Both image classes are required."},
            "I-AP": {"status": "available" if labels[1] else "unavailable",
                     "reason": ("Only positive labeled images: AP is defined as 1, but cannot assess normal/abnormal separation."
                                if labels[1] and not labels[0] else "Positive image labels exist." if labels[1]
                                else "At least one anomalous labeled image is required."),
                     "definition": "image average precision"},
            "P-AUROC": {"status": "potential" if pixel_possible else "unavailable", "reason": pixel_reason},
            "P-PRO": {"status": "potential" if pixel_possible else "unavailable", "reason": pixel_reason,
                      "definition": "equal-region PRO area normalized over FPR<=0.3"},
        },
    }


def audit(data_root: str | Path, output: str | Path | None = None) -> dict:
    root = Path(data_root).resolve()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        datasets = discover_datasets(root)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "data_root": str(root),
        "evaluation_protocol": "dataset_test_v2", "split": "test_except_kvasir_all",
        "audit_type": "file existence and annotation availability; no measured model metrics",
        "mask_contents_validated": False,
        "notes": [
            "Only explicit test partitions are evaluated. Metadata test lists are valid explicit partitions.",
            "Kvasir uses all paired images/masks by explicit request; no unsplit/train fallback for other datasets.",
            "Every dataset is evaluated as one combined test set; no per-category metrics or macro summaries.",
            "Known normal images have implicit zero masks; unannotated anomalies never do.",
            "I-AP is image average precision, not pixel AP. Positive-only image AP=1 is mathematically defined but degenerate.",
            "VisA test selects source-model weights, so it is not an independent held-out source test.",
            "DAGM uses Test/Label/Labels.txt; supplied region masks are the dataset ground truth.",
        ],
        "discovery_warnings": [str(item.message) for item in captured], "datasets": {},
    }
    for name, samples in datasets.items():
        evaluation_split(samples, name)
        summary = summarize(samples)
        summary["status"] = "ready" if samples else "skipped"
        summary["file_checks"] = {
            "image_paths_checked": len(samples),
            "mask_paths_checked": sum(s.mask_path is not None for s in samples),
            "missing_images": [str(s.path) for s in samples if not s.path.is_file()],
            "missing_masks": [str(s.mask_path) for s in samples if s.mask_path is not None and not s.mask_path.is_file()],
        }
        if name.lower() == "visa":
            summary["authoritative_source"] = "split_csv/2cls_highshot.csv: test only"
        elif name.lower() == "dagm":
            summary["authoritative_source"] = "Class*/Test/Label/Labels.txt"
        elif name.lower() == "kvasir":
            summary["authoritative_source"] = "all images/masks pairs, explicitly requested"
        else:
            summary["authoritative_source"] = "explicit test directories or metadata test partition"
        report["datasets"][name] = summary
    try:
        train, test = visa_split(root, "train"), visa_split(root, "test")
        overlap = {s.path for s in train} & {s.path for s in test}
        # Source TRAIN is checked only for training/build provenance, never evaluated here.
        report["visa_source_protocol"] = {
            "training_images": len(train), "training_normal": sum(s.label == 0 for s in train),
            "training_anomaly": sum(s.label == 1 for s in train), "model_selection_test_images": len(test),
            "train_test_path_overlap": [str(path) for path in sorted(overlap)],
            "all_train_anomalies_have_masks": all(s.mask_path is not None for s in train if s.label == 1),
            "training_files_exist": all(s.path.is_file() and (s.mask_path is None or s.mask_path.is_file()) for s in train),
        }
    except (OSError, ValueError) as error:
        report["visa_source_protocol"] = {"error": str(error)}
    report["totals"] = summarize([sample for samples in datasets.values() for sample in samples])
    if output is not None:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "runs" / "data_audit_test_only.json")
    args = parser.parse_args()
    report = audit(args.data_root, args.output)
    print(f"{'Dataset':<16} {'Test images':>12} {'Normal':>8} {'Anomaly':>9} {'Masks':>8} {'Status':>10}")
    for name, entry in report["datasets"].items():
        print(f"{name:<16} {entry['images']:>12} {entry['normal']:>8} {entry['anomaly']:>9} {entry['explicit_masks']:>8} {entry['status']:>10}")
    print(f"Test-only audit written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
