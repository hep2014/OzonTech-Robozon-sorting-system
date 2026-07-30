from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    # Скрипт должен запускаться из корня проекта без установки пакета.
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.cv_baseline import (
    evaluate_rows,
    load_manifest_rows,
    summarize_detections,
    write_evaluation,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a simple CV bbox baseline on a Blender dataset.")
    parser.add_argument(
        "dataset",
        type=Path,
        help="Dataset directory with manifest.csv, images, masks and annotations.",
    )
    parser.add_argument(
        "--detector",
        choices=["rgb-warm", "oracle-mask"],
        default="rgb-warm",
        help="rgb-warm uses rendered RGB; oracle-mask uses generated masks as an upper-bound sanity check.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only first N manifest rows.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for summary.json and detections.csv.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    dataset_root = args.dataset.resolve()
    blender_root = dataset_root.parents[1]
    output_dir = args.output_dir or dataset_root / "cv_baseline" / args.detector
    rows = load_manifest_rows(dataset_root, limit=args.limit)
    detections = evaluate_rows(rows, blender_root=blender_root, detector=args.detector)
    summary = summarize_detections(detections, detector=args.detector)
    summary["dataset"] = str(dataset_root)
    summary["output_dir"] = str(output_dir)
    write_evaluation(output_dir, detections, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
