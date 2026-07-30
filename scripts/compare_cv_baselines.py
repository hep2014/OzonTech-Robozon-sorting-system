from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    # Скрипт запускается из корня проекта без установки локального пакета.
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.cv_compare import collect_comparison_rows, write_comparison


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a combined CV baseline comparison report.")
    parser.add_argument("dataset", type=Path, help="Dataset directory with cv_baseline outputs.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Report directory.")
    parser.add_argument("--yolo-summary", type=Path, default=None, help="Optional YOLO validation summary JSON.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    dataset_root = args.dataset.resolve()
    output_dir = args.output_dir or dataset_root / "cv_baseline" / "comparison"
    rows = collect_comparison_rows(dataset_root, yolo_summary=args.yolo_summary)
    summary = write_comparison(output_dir, rows)
    summary["dataset"] = str(dataset_root)
    summary["output_dir"] = str(output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
