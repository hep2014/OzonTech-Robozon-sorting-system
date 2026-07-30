from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    # Скрипт запускается из корня проекта без установки локального пакета.
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.cv_baseline import load_manifest_rows
from src.cv_learning_baseline import SplitConfig
from src.yolo_export import export_yolo_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export a Blender manifest dataset to YOLO detection format.")
    parser.add_argument(
        "dataset",
        type=Path,
        help="Dataset directory with manifest.csv and RGB images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output YOLO dataset directory. Defaults to <dataset>/yolo/<class-mode>.",
    )
    parser.add_argument(
        "--class-mode",
        choices=["product", "object", "zone"],
        default="product",
        help="YOLO class target: one product class, object_id classes, or B/C/D target zones.",
    )
    parser.add_argument(
        "--copy-mode",
        choices=["hardlink", "copy"],
        default="hardlink",
        help="Use hardlinks to avoid duplicating images; falls back to copy when hardlink is unavailable.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for deterministic per-object split.")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Per-object train split ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Per-object validation split ratio.")
    parser.add_argument("--limit", type=int, default=None, help="Use only first N manifest rows for a quick smoke export.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    dataset_root = args.dataset.resolve()
    blender_root = dataset_root.parents[1]
    output_dir = args.output_dir or dataset_root / "yolo" / args.class_mode
    rows = load_manifest_rows(dataset_root, limit=args.limit)

    summary = export_yolo_dataset(
        rows,
        blender_root=blender_root,
        output_dir=output_dir,
        class_mode=args.class_mode,
        copy_mode=args.copy_mode,
        split_config=SplitConfig(train_ratio=args.train_ratio, val_ratio=args.val_ratio, seed=args.seed),
    )
    summary["dataset"] = str(dataset_root)
    summary["split"] = {
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
