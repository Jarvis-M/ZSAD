"""CV-RPM command-line entry point. Run `python run.py --help`."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="CV-RPM V7 Post — train on VisA and evaluate external datasets")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Joint single-stage training, then automatically evaluate target datasets")
    training.add_argument("--config", default=str(Path(__file__).resolve().parent / "configs/v7_post.yaml"))
    training.add_argument("--data-root")
    training.add_argument("--output")
    training.add_argument("--device")
    training.add_argument("--epochs", type=int, help="Total joint-training epochs (V7 Post default 20)")
    training.add_argument("--resume", help="Resume the v7 training run from its last.pt checkpoint")
    training.add_argument("--skip-test", action="store_true", help="Finalize best checkpoint without external evaluation")
    evaluation = commands.add_parser("evaluate", help="Evaluate weights with their matching source-training memories")
    evaluation.add_argument("--checkpoint", default="runs/cvrpm_v7_post_no_mlf_20epochs/best.pt")
    evaluation.add_argument("--data-root")
    evaluation.add_argument("--output")
    evaluation.add_argument("--device")
    evaluation.add_argument("--backbone-repo", help="Local DINOv3 checkout if the checkpoint moved")
    evaluation.add_argument("--backbone-weights", help="Local DINOv3 weights if the checkpoint moved")
    evaluation.add_argument("--exclude-visa", action=argparse.BooleanOptionalAction, default=True,
                            help="Omit VisA from external evaluation (default)")
    evaluation.add_argument("--save-maps", action="store_true")
    evaluation.add_argument("--fusion", choices=["head", "memory", "hybrid"], help="Use checkpoint scoring by default")
    evaluation.add_argument("--ablations", action="store_true", help="Also evaluate head, memory, and hybrid on the same selected weights")
    checking = commands.add_parser("inspect", help="Audit actual dataset labels and masks")
    checking.add_argument("--data-root", default="data")
    checking.add_argument("--output", default="runs/data_audit.json")
    small = commands.add_parser("smoke", help="Run a tiny complete training/evaluation verification on generated fixtures")
    small.add_argument("--output", default="runs/smoke_v7_post")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.command == "train":
        from cvrpm.config import load_config
        from cvrpm.engine import train
        overrides = {key: value for key, value in [("data_root", args.data_root), ("output_dir", args.output), ("device", args.device)] if value is not None}
        if args.epochs is not None:
            overrides["training"] = {"epochs": args.epochs}
        path = train(load_config(args.config, overrides), args.resume, args.skip_test)
        print(f"Best finalized checkpoint: {path}")
    elif args.command == "evaluate":
        from cvrpm.engine import evaluate_checkpoint
        overrides = {key: value for key, value in [("data_root", args.data_root), ("output_dir", args.output), ("device", args.device)] if value is not None}
        overrides["evaluation"] = {"exclude_visa": args.exclude_visa}
        paths = {"repo": args.backbone_repo, "weights": args.backbone_weights}
        if any(paths.values()):
            overrides["backbone"] = {k: v for k, v in paths.items() if v}
        if args.save_maps:
            overrides["evaluation"]["save_maps"] = True
        if args.ablations:
            overrides["evaluation"]["ablations"] = True
        if args.fusion is not None:
            overrides["evaluation"]["fusion"] = args.fusion
        evaluate_checkpoint(args.checkpoint, overrides)
    elif args.command == "inspect":
        from scripts.audit_data import audit
        report = audit(Path(args.data_root), Path(args.output))
        print(f"Audited {len(report['datasets'])} datasets; report: {Path(args.output).resolve()}")
    elif args.command == "smoke":
        from cvrpm.smoke import smoke
        print(f"Smoke-only finalized checkpoint: {smoke(args.output)}")


if __name__ == "__main__":
    main()
