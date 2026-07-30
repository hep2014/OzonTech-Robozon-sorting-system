from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    # Скрипт запускается из корня проекта без установки локального пакета.
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.yolo_runtime import train_yolo_detector, ultralytics_available, validate_yolo_detector


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train or validate an optional Ultralytics YOLO detector.")
    parser.add_argument("data_yaml", type=Path, help="YOLO data.yaml exported by scripts/export_yolo_dataset.py.")
    parser.add_argument("--model", default="yolo11n.pt", help="Ultralytics model name or local .pt weights.")
    parser.add_argument("--project", type=Path, default=Path("runs/yolo"), help="Output project directory.")
    parser.add_argument("--name", default="sorting_detector", help="Run name inside the project directory.")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument("--device", default=None, help="Ultralytics device value, e.g. cpu, 0, 0,1.")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers; 0 is safer on Windows.")
    parser.add_argument("--seed", type=int, default=42, help="Training seed.")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience.")
    parser.add_argument("--validate-only", type=Path, default=None, help="Validate existing .pt weights instead of training.")
    parser.add_argument("--val-split", default="val", choices=["train", "val", "test"], help="Split used for validation.")
    parser.add_argument("--dry-run", action="store_true", help="Check paths and runtime availability without importing torch.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    data_yaml = args.data_yaml.resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(data_yaml)

    if args.dry_run:
        summary = {
            "data_yaml": str(data_yaml),
            "model": args.model,
            "project": str(args.project),
            "name": args.name,
            "ultralytics_available": ultralytics_available(),
            "runtime_install_hint": "python -m pip install -r requirements-yolo.txt",
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.validate_only is not None:
        summary = validate_yolo_detector(
            weights=args.validate_only.resolve(),
            data_yaml=data_yaml,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            split=args.val_split,
        )
    else:
        summary = train_yolo_detector(
            data_yaml=data_yaml,
            model=args.model,
            project=args.project,
            name=args.name,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            seed=args.seed,
            patience=args.patience,
        )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
