from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    # Скрипт можно запускать из корня проекта без установки пакета в editable-режиме.
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.cv_baseline import load_manifest_rows
from src.cv_learning_baseline import (
    SplitConfig,
    evaluate_calibrated_rows,
    fit_bbox_calibrator,
    infer_image_size,
    split_rows_by_object,
    summarize_calibrated_detections,
    write_calibrated_evaluation,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a lightweight learned bbox baseline on a Blender dataset.")
    parser.add_argument(
        "dataset",
        type=Path,
        help="Dataset directory with manifest.csv and RGB images.",
    )
    parser.add_argument(
        "--detector",
        choices=["rgb-warm"],
        default="rgb-warm",
        help="Raw detector whose bbox predictions will be calibrated.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for deterministic stratified split.")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Per-object train split ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Per-object validation split ratio.")
    parser.add_argument("--ridge-alpha", type=float, default=0.0001, help="Ridge regularization strength.")
    parser.add_argument("--limit", type=int, default=None, help="Use only first N manifest rows for a quick smoke run.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for model.json, summary.json and detections.csv.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    dataset_root = args.dataset.resolve()
    blender_root = dataset_root.parents[1]
    output_dir = args.output_dir or dataset_root / "cv_baseline" / "rgb-warm-bbox-calibrator"

    rows = [row for row in load_manifest_rows(dataset_root, limit=args.limit) if row.get("status") == "ok"]
    split_config = SplitConfig(train_ratio=args.train_ratio, val_ratio=args.val_ratio, seed=args.seed)
    splits = split_rows_by_object(rows, split_config)
    image_size = infer_image_size(rows, blender_root=blender_root)
    raw_bbox_cache = {}

    model = fit_bbox_calibrator(
        splits["train"],
        blender_root=blender_root,
        image_size=image_size,
        detector=args.detector,
        ridge_alpha=args.ridge_alpha,
        raw_bbox_cache=raw_bbox_cache,
    )

    detections = []
    for split_name in ["train", "val", "test"]:
        detections.extend(
            evaluate_calibrated_rows(
                splits[split_name],
                split=split_name,
                blender_root=blender_root,
                model=model,
                raw_bbox_cache=raw_bbox_cache,
            )
        )

    summary = summarize_calibrated_detections(detections)
    summary["dataset"] = str(dataset_root)
    summary["output_dir"] = str(output_dir)
    summary["detector"] = args.detector
    summary["ridge_alpha"] = args.ridge_alpha
    summary["split"] = {
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "train_samples": len(splits["train"]),
        "val_samples": len(splits["val"]),
        "test_samples": len(splits["test"]),
    }

    write_calibrated_evaluation(output_dir, model=model, detections=detections, summary=summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if all(item["errors"] == 0 for item in summary["by_split"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
