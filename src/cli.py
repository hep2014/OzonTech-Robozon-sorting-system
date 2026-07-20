import argparse
import json
import sys
from collections import Counter
from pathlib import Path

if __package__ in {None, ""}:
    # При запуске `python src/cli.py` добавляем корень проекта, чтобы импорт `src.*` работал.
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import SortingConfig
from src.pipeline import analyze_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Classify STL/STEP products into sorting zones B, C or D."
    )
    parser.add_argument("input", type=Path, help="Model file or directory with models")
    parser.add_argument("--output", type=Path, default=Path("results"), help="Output directory")
    parser.add_argument("--no-recursive", action="store_true", help="Do not scan subdirectories")
    parser.add_argument(
        "--scale-to-mm",
        type=float,
        default=1.0,
        help="Scale applied to STL coordinates before interpreting them as millimeters",
    )
    parser.add_argument(
        "--inclusive-limits",
        action="store_true",
        help="Treat exactly 10 and exactly maximum dimensions as valid",
    )
    parser.add_argument(
        "--circularity-threshold",
        type=float,
        default=0.8,
        help="Threshold for approximated r_in/r_out circularity",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = SortingConfig(
        scale_to_mm=args.scale_to_mm,
        strict_dimension_limits=not args.inclusive_limits,
        circularity_threshold=args.circularity_threshold,
    )

    results = analyze_path(
        args.input,
        args.output,
        config=config,
        recursive=not args.no_recursive,
    )

    statuses = Counter(result.processing_status for result in results)
    classes = Counter(result.class_id for result in results if result.class_id is not None)
    summary = {
        "processed": len(results),
        "statuses": dict(statuses),
        "classes": dict(classes),
        "output_directory": str(args.output),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if statuses.get("error", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
