#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT
CONFIG_DIR = ROOT / "configs"
BASELINE_DIR = CONFIG_DIR / "baselines"

MODEL_SPECS = {
    "yolov8n": BASELINE_DIR / "yolov8n.yaml",
    "yolov9t": BASELINE_DIR / "yolov9t.yaml",
    "yolov10n": BASELINE_DIR / "yolov10n.yaml",
    "yolo11n": BASELINE_DIR / "yolo11n.yaml",
    "ours": CONFIG_DIR / "dymix-dfnet.yaml",
}

COMMON_ARGS = {
    "task": "detect",
    "epochs": 200,
    "patience": 100,
    "batch": 32,
    "imgsz": 640,
    "save": True,
    "save_period": 1,
    "cache": False,
    "workers": 8,
    "pretrained": False,
    "optimizer": "SGD",
    "verbose": True,
    "deterministic": True,
    "rect": False,
    "cos_lr": False,
    "close_mosaic": 0,
    "resume": False,
    "amp": True,
    "fraction": 1.0,
    "profile": False,
    "freeze": None,
    "multi_scale": False,
    "overlap_mask": True,
    "mask_ratio": 4,
    "dropout": 0.0,
    "val": True,
    "split": "val",
    "save_json": False,
    "iou": 0.7,
    "max_det": 300,
    "half": False,
    "dnn": False,
    "plots": True,
    "augment": False,
    "agnostic_nms": False,
    "retina_masks": False,
    "show_labels": True,
    "show_conf": True,
    "show_boxes": True,
    "format": "torchscript",
    "keras": False,
    "optimize": False,
    "int8": False,
    "dynamic": False,
    "simplify": True,
    "nms": False,
    "lr0": 0.01,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    "warmup_momentum": 0.8,
    "warmup_bias_lr": 0.1,
    "box": 7.5,
    "cls": 0.5,
    "dfl": 1.5,
    "pose": 12.0,
    "kobj": 1.0,
    "nbs": 64,
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "degrees": 0.0,
    "translate": 0.1,
    "scale": 0.5,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.5,
    "bgr": 0.0,
    "mosaic": 1.0,
    "mixup": 0.0,
    "cutmix": 0.0,
    "copy_paste": 0.0,
    "copy_paste_mode": "flip",
    "auto_augment": "randaugment",
    "erasing": 0.4,
    "tracker": "botsort.yaml",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run same-level YOLO benchmark with unified hyperparameters.")
    parser.add_argument("--data", required=True, help="Path to data.yaml on the training machine.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_SPECS),
        choices=list(MODEL_SPECS),
        help="Subset of models to train.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0], help="One or more random seeds.")
    parser.add_argument(
        "--project",
        default="runs/same_level",
        help="Output project directory for Ultralytics training runs.",
    )
    parser.add_argument("--device", default=None, help="Device string passed to Ultralytics, e.g. 0 or 0,1.")
    parser.add_argument("--workers", type=int, default=None, help="Override dataloader workers.")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs.")
    parser.add_argument("--patience", type=int, default=None, help="Override early-stop patience.")
    parser.add_argument("--dry-run", action="store_true", help="Print the planned runs without importing Ultralytics.")
    return parser.parse_args()


def build_train_args(args: argparse.Namespace, model_key: str, seed: int) -> dict:
    train_args = dict(COMMON_ARGS)
    model_path = MODEL_SPECS[model_key]
    train_args["data"] = str(Path(args.data).expanduser())
    train_args["model"] = str(model_path.relative_to(ROOT) if args.dry_run else model_path)
    train_args["project"] = str(Path(args.project).expanduser()) if not args.dry_run else args.project
    train_args["name"] = f"{model_key}_seed{seed}"
    train_args["seed"] = seed

    if args.device is not None:
        train_args["device"] = args.device
    if args.workers is not None:
        train_args["workers"] = args.workers
    if args.batch is not None:
        train_args["batch"] = args.batch
    if args.epochs is not None:
        train_args["epochs"] = args.epochs
    if args.patience is not None:
        train_args["patience"] = args.patience

    return train_args


def write_manifest(project_dir: Path, args: argparse.Namespace) -> None:
    project_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "data": str(Path(args.data).expanduser()),
        "models": {name: str(path.relative_to(ROOT)) for name, path in MODEL_SPECS.items()},
        "selected_models": args.models,
        "seeds": args.seeds,
        "common_args": COMMON_ARGS,
    }
    (project_dir / "benchmark_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()

    planned_runs = []
    for model_key in args.models:
        for seed in args.seeds:
            planned_runs.append(build_train_args(args, model_key, seed))

    if args.dry_run:
        print(json.dumps(planned_runs, indent=2))
        return 0

    project_dir = Path(args.project).expanduser()
    write_manifest(project_dir, args)

    sys.path.insert(0, str(PROJECT_ROOT))
    from ultralytics import YOLO

    for train_args in planned_runs:
        model = YOLO(train_args["model"])
        model.train(**train_args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
