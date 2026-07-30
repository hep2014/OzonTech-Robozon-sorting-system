from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from src.cv_baseline import BoundingBox, detect_bbox_from_rgb
from src.cv_learning_baseline import BBoxCalibrationModel
from src.models import CLASS_NAMES
from src.yolo_runtime import predict_yolo_detections


DetectorMode = Literal["rgb-warm", "calibrated-rgb-warm", "yolo"]
YoloClassMode = Literal["object", "zone", "product"]


@dataclass(frozen=True, slots=True)
class ExpectedObjectClass:
    """Ожидаемый rule-based класс для объекта из models/expected_classes.csv."""

    object_id: str
    model_name: str
    class_id: str
    target_zone: str
    reason: str
    is_dimension_valid: bool
    has_circular_section: bool


@dataclass(frozen=True, slots=True)
class RoutedDetection:
    """Единый результат CV inference и сортировочного решения."""

    detector: str
    image_file: str
    bbox: list[int] | None
    confidence: float | None
    object_id: str | None
    class_id: str | None
    class_name: str | None
    target_zone: str | None
    command: str
    reason: str
    status: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Вернуть JSON-ready представление результата."""

        return asdict(self)


def safe_identifier(value: str) -> str:
    """Повторить slug-логику Blender-датасета без импорта bpy."""

    allowed_characters = []
    for character in value.lower():
        if character.isalnum():
            allowed_characters.append(character)
        elif character in {" ", "-", ".", "x", "_", "х", "×"}:
            allowed_characters.append("_")

    result = "".join(allowed_characters)
    while "__" in result:
        result = result.replace("__", "_")
    return result.strip("_") or "model"


def parse_bool(value: str) -> bool:
    """Прочитать bool из CSV-строки."""

    return value.strip().lower() in {"1", "true", "yes", "y"}


def load_expected_class_index(path: Path) -> dict[str, ExpectedObjectClass]:
    """Загрузить таблицу object_id -> rule-based class/zone."""

    index: dict[str, ExpectedObjectClass] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            model_name = row["model_name"]
            object_id = safe_identifier(model_name)
            if object_id in index:
                continue

            index[object_id] = ExpectedObjectClass(
                object_id=object_id,
                model_name=model_name,
                class_id=row["expected_class"],
                target_zone=row["expected_zone"],
                reason=row["expected_reason"],
                is_dimension_valid=parse_bool(row["expect_dimension_valid"]),
                has_circular_section=parse_bool(row["expect_circular_section"]),
            )
    return index


def load_bbox_calibration_model(path: Path) -> BBoxCalibrationModel:
    """Загрузить маленькую JSON-модель bbox-calibrator."""

    data = json.loads(path.read_text(encoding="utf-8"))
    return BBoxCalibrationModel(
        image_width=int(data["image_width"]),
        image_height=int(data["image_height"]),
        ridge_alpha=float(data["ridge_alpha"]),
        detector=str(data["detector"]),
        weights=data["weights"],
        feature_names=list(data["feature_names"]),
    )


def routing_command_for_zone(target_zone: str | None) -> str:
    """Преобразовать class/zone в команду исполнительной части."""

    if target_zone == "B":
        return "route_to_zone_b"
    if target_zone == "C":
        return "route_to_zone_c"
    if target_zone == "D":
        return "route_to_zone_d"
    return "manual_review"


def route_from_object_id(
    *,
    detector: str,
    image_file: Path,
    bbox: BoundingBox | None,
    confidence: float | None,
    object_id: str | None,
    expected_index: dict[str, ExpectedObjectClass],
    fallback_reason: str,
) -> RoutedDetection:
    """Связать CV detection с rule-based таблицей классов."""

    if bbox is None:
        return RoutedDetection(
            detector=detector,
            image_file=str(image_file),
            bbox=None,
            confidence=confidence,
            object_id=object_id,
            class_id=None,
            class_name=None,
            target_zone=None,
            command="manual_review",
            reason="object_not_detected",
            status="missed",
        )

    normalized_object_id = safe_identifier(object_id) if object_id else None
    expected = expected_index.get(normalized_object_id or "")
    if expected is None:
        return RoutedDetection(
            detector=detector,
            image_file=str(image_file),
            bbox=bbox.to_list(),
            confidence=confidence,
            object_id=normalized_object_id,
            class_id=None,
            class_name=None,
            target_zone=None,
            command="manual_review",
            reason=fallback_reason,
            status="unclassified",
            error="object_id is missing or absent in expected class index",
        )

    return RoutedDetection(
        detector=detector,
        image_file=str(image_file),
        bbox=bbox.to_list(),
        confidence=confidence,
        object_id=expected.object_id,
        class_id=expected.class_id,
        class_name=CLASS_NAMES[expected.class_id],
        target_zone=expected.target_zone,
        command=routing_command_for_zone(expected.target_zone),
        reason=expected.reason,
        status="ok",
    )


def infer_with_rgb_detector(
    *,
    image_file: Path,
    object_id: str | None,
    expected_index: dict[str, ExpectedObjectClass],
    calibrator_model: BBoxCalibrationModel | None = None,
) -> RoutedDetection:
    """Запустить rgb-warm detection и опциональную bbox-калибровку."""

    raw_bbox = detect_bbox_from_rgb(image_file)
    detector_name = "rgb-warm"
    predicted_bbox = raw_bbox
    if calibrator_model is not None and raw_bbox is not None:
        detector_name = "calibrated-rgb-warm"
        predicted_bbox = calibrator_model.predict(raw_bbox)

    return route_from_object_id(
        detector=detector_name,
        image_file=image_file,
        bbox=predicted_bbox,
        confidence=None,
        object_id=object_id,
        expected_index=expected_index,
        fallback_reason="object_id_required_for_classical_cv",
    )


def infer_with_yolo_detector(
    *,
    image_file: Path,
    weights: Path,
    expected_index: dict[str, ExpectedObjectClass],
    class_mode: YoloClassMode,
    imgsz: int = 640,
    confidence: float = 0.25,
    device: str | None = None,
) -> RoutedDetection:
    """Запустить YOLO inference и превратить лучший bbox в сортировочную команду."""

    detections = predict_yolo_detections(
        weights=weights,
        image_path=image_file,
        imgsz=imgsz,
        confidence=confidence,
        device=device,
    )
    if not detections:
        return route_from_object_id(
            detector="yolo",
            image_file=image_file,
            bbox=None,
            confidence=None,
            object_id=None,
            expected_index=expected_index,
            fallback_reason="yolo_no_detection",
        )

    best = detections[0]
    if class_mode == "zone":
        target_zone = best.class_name
        class_id = target_zone if target_zone in CLASS_NAMES else None
        return RoutedDetection(
            detector="yolo",
            image_file=str(image_file),
            bbox=best.bbox.to_list(),
            confidence=best.confidence,
            object_id=None,
            class_id=class_id,
            class_name=CLASS_NAMES[class_id] if class_id else None,
            target_zone=target_zone if class_id else None,
            command=routing_command_for_zone(target_zone),
            reason="zone_predicted_by_yolo",
            status="ok" if class_id else "unclassified",
        )

    return route_from_object_id(
        detector="yolo",
        image_file=image_file,
        bbox=best.bbox,
        confidence=best.confidence,
        object_id=best.class_name if class_mode == "object" else None,
        expected_index=expected_index,
        fallback_reason="product_mode_needs_external_classifier",
    )
