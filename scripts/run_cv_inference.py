from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    # Скрипт запускается из корня проекта без установки локального пакета.
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.cv_inference import (
    infer_with_rgb_detector,
    infer_with_yolo_detector,
    load_bbox_calibration_model,
    load_expected_class_index,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run CV inference and convert detection into a sorting command.")
    parser.add_argument("image", type=Path, help="RGB image file.")
    parser.add_argument(
        "--detector",
        choices=["rgb-warm", "calibrated-rgb-warm", "yolo"],
        default="rgb-warm",
        help="Detector used for bbox/object inference.",
    )
    parser.add_argument("--object-id", default=None, help="Known object_id for non-YOLO detectors.")
    parser.add_argument("--expected-classes", type=Path, default=Path("models/expected_classes.csv"))
    parser.add_argument("--calibrator-model", type=Path, default=None, help="Path to rgb-warm-bbox-calibrator/model.json.")
    parser.add_argument("--yolo-weights", type=Path, default=None, help="YOLO .pt weights for detector=yolo.")
    parser.add_argument("--yolo-class-mode", choices=["object", "zone", "product"], default="object")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    image_file = args.image.resolve()
    expected_index = load_expected_class_index(args.expected_classes.resolve())

    if args.detector == "yolo":
        if args.yolo_weights is None:
            raise ValueError("--yolo-weights is required for detector=yolo")
        result = infer_with_yolo_detector(
            image_file=image_file,
            weights=args.yolo_weights.resolve(),
            expected_index=expected_index,
            class_mode=args.yolo_class_mode,
            imgsz=args.imgsz,
            confidence=args.confidence,
            device=args.device,
        )
    else:
        calibrator = None
        if args.detector == "calibrated-rgb-warm":
            if args.calibrator_model is None:
                raise ValueError("--calibrator-model is required for detector=calibrated-rgb-warm")
            calibrator = load_bbox_calibration_model(args.calibrator_model.resolve())

        result = infer_with_rgb_detector(
            image_file=image_file,
            object_id=args.object_id,
            expected_index=expected_index,
            calibrator_model=calibrator,
        )

    output = result.to_dict()
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0 if result.status in {"ok", "unclassified", "missed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
