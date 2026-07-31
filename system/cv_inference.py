from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

from system.classifier import dimensions_are_valid
from system.config import SortingConfig
from system.cv_baseline import BoundingBox, VisualObjectFeatures, detect_visual_features_from_rgb
from system.cv_learning_baseline import BBoxCalibrationModel
from system.models import CLASS_NAMES
from system.yolo_runtime import predict_yolo_detections


DetectorMode = Literal["rgb-warm", "calibrated-rgb-warm", "yolo"]
YoloClassMode = Literal["object", "zone", "product"]


@dataclass(frozen=True, slots=True)
class ExpectedObjectClass:
    """Ожидаемый rule-based класс для объекта из system/models/expected_classes.csv."""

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
    features: dict[str, Any] | None = None
    visual_decision: dict[str, Any] | None = None
    dimensions_mm: list[float] | None = None
    classification_source: str = "visual_baseline"

    def to_dict(self) -> dict[str, Any]:
        """Вернуть JSON-ready представление результата."""

        return asdict(self)


@dataclass(frozen=True, slots=True)
class VisualRouteDecision:
    """Решение visual baseline о классе и маршруте без lookup по имени модели."""

    class_id: str
    target_zone: str
    reason: str
    confidence: float
    dimensions_mm: tuple[float, float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Вернуть объяснение visual-решения для записи в inference JSON."""

        data = asdict(self)
        if self.dimensions_mm is not None:
            data["dimensions_mm"] = list(self.dimensions_mm)
        return data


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


def classify_visual_features(
    features: VisualObjectFeatures,
    *,
    object_id: str | None = None,
    sorting_config: SortingConfig | None = None,
) -> VisualRouteDecision:
    """Классифицировать найденный объект по визуальным признакам, а не по справочнику имен."""

    config = sorting_config or SortingConfig()
    dimensions_mm = parse_dimensions_hint(object_id)
    if dimensions_mm is not None and not dimensions_are_valid(dimensions_mm, config=config):
        return VisualRouteDecision(
            class_id="C",
            target_zone="C",
            reason="dimensions_hint_out_of_range",
            confidence=0.92,
            dimensions_mm=dimensions_mm,
        )

    if _is_visual_size_outlier(features):
        return VisualRouteDecision(
            class_id="C",
            target_zone="C",
            reason="visual_size_out_of_range",
            confidence=0.74,
            dimensions_mm=dimensions_mm,
        )

    if _is_visual_circular_or_cylindrical(features):
        return VisualRouteDecision(
            class_id="D",
            target_zone="D",
            reason="visual_circular_or_cylindrical_shape",
            confidence=0.78,
            dimensions_mm=dimensions_mm,
        )

    return VisualRouteDecision(
        class_id="B",
        target_zone="B",
        reason="visual_size_valid_and_shape_not_circular",
        confidence=0.68 if dimensions_mm is None else 0.86,
        dimensions_mm=dimensions_mm,
    )


def parse_dimensions_hint(value: str | None) -> tuple[float, float, float] | None:
    """Извлечь размеры вида 300x200x200 или 300х200х200 из необязательной подсказки."""

    if not value:
        return None

    match = re.search(
        r"(\d+(?:[.,]\d+)?)\s*[xх×]\s*(\d+(?:[.,]\d+)?)\s*[xх×]\s*(\d+(?:[.,]\d+)?)",
        value.lower(),
    )
    if match is None:
        return None

    return tuple(float(item.replace(",", ".")) for item in match.groups())  # type: ignore[return-value]


def _is_visual_size_outlier(features: VisualObjectFeatures) -> bool:
    """Оценить класс C по видимому размеру объекта в кадре, когда реальных миллиметров нет."""

    too_small = (
        features.area_ratio < 0.004
        or features.max_extent_ratio < 0.085
        or features.min_extent_ratio < 0.045
    )
    too_large = features.area_ratio > 0.20 or features.min_extent_ratio > 0.55
    return too_small or too_large


def _is_visual_circular_or_cylindrical(features: VisualObjectFeatures) -> bool:
    """Оценить класс D по форме маски: круглая, цилиндрическая или сильно вытянутая деталь."""

    elongated_cylinder = (
        features.elongation >= 3.2
        and features.area_ratio <= 0.10
        and features.fill_ratio <= 0.72
        and (features.aspect_ratio >= 2.2 or features.aspect_ratio <= 0.45)
    )
    solid_round_shape = (
        features.circularity >= 0.60
        and 0.68 <= features.fill_ratio <= 0.92
        and 0.75 <= features.aspect_ratio <= 1.55
        and features.area_ratio <= 0.18
    )
    compact_round_shape = features.circularity >= 0.54 and features.fill_ratio <= 0.45 and features.area_ratio <= 0.08
    sparse_round_projection = (
        features.area_ratio <= 0.055
        and features.fill_ratio <= 0.36
        and features.max_extent_ratio >= 0.20
    )
    return elongated_cylinder or solid_round_shape or compact_round_shape or sparse_round_projection


def route_from_object_id(
    *,
    detector: str,
    image_file: Path,
    bbox: BoundingBox | None,
    confidence: float | None,
    object_id: str | None,
    expected_index: dict[str, ExpectedObjectClass],
    fallback_reason: str,
    classification_source: str = "expected_index",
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
            classification_source="detector",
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
            classification_source=classification_source,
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
        classification_source=classification_source,
    )


def infer_with_rgb_detector(
    *,
    image_file: Path,
    object_id: str | None = None,
    expected_index: dict[str, ExpectedObjectClass] | None = None,
    calibrator_model: BBoxCalibrationModel | None = None,
    sorting_config: SortingConfig | None = None,
    visual_features: VisualObjectFeatures | None = None,
) -> RoutedDetection:
    """Запустить visual baseline: найти объект, извлечь признаки и выдать маршрут B/C/D."""

    features = visual_features or detect_visual_features_from_rgb(image_file)
    detector_name = "rgb-warm"
    if features is None:
        return RoutedDetection(
            detector=detector_name,
            image_file=str(image_file),
            bbox=None,
            confidence=None,
            object_id=safe_identifier(object_id) if object_id else None,
            class_id=None,
            class_name=None,
            target_zone=None,
            command="manual_review",
            reason="object_not_detected",
            status="missed",
            classification_source="visual_baseline",
        )

    predicted_bbox = features.bbox
    if calibrator_model is not None:
        detector_name = "calibrated-rgb-warm"
        predicted_bbox = calibrator_model.predict(features.bbox)

    decision = classify_visual_features(features, object_id=object_id, sorting_config=sorting_config)
    return RoutedDetection(
        detector=detector_name,
        image_file=str(image_file),
        bbox=predicted_bbox.to_list(),
        confidence=decision.confidence,
        object_id=safe_identifier(object_id) if object_id else None,
        class_id=decision.class_id,
        class_name=CLASS_NAMES[decision.class_id],
        target_zone=decision.target_zone,
        command=routing_command_for_zone(decision.target_zone),
        reason=decision.reason,
        status="ok",
        features=features.to_dict(),
        visual_decision=decision.to_dict(),
        dimensions_mm=list(decision.dimensions_mm) if decision.dimensions_mm is not None else None,
        classification_source="visual_baseline",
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
    object_hint: str | None = None,
    visual_features: VisualObjectFeatures | None = None,
    sorting_config: SortingConfig | None = None,
) -> RoutedDetection:
    """Запустить YOLO inference и превратить лучший bbox в сортировочную команду."""

    visual_decision = (
        classify_visual_features(visual_features, object_id=object_hint, sorting_config=sorting_config)
        if visual_features is not None
        else None
    )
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
        detection = RoutedDetection(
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
            features=visual_features.to_dict() if visual_features is not None else None,
            visual_decision=visual_decision.to_dict() if visual_decision is not None else None,
            classification_source="yolo_zone_detector",
        )
        return _apply_visual_priority_override(detection, visual_decision)

    detection = route_from_object_id(
        detector="yolo",
        image_file=image_file,
        bbox=best.bbox,
        confidence=best.confidence,
        object_id=best.class_name if class_mode == "object" else None,
        expected_index=expected_index,
        fallback_reason="product_mode_needs_external_classifier",
        classification_source="yolo_object_detector",
    )
    detection = _with_visual_context(detection, visual_features, visual_decision)
    return _apply_visual_priority_override(detection, visual_decision)


def _with_visual_context(
    detection: RoutedDetection,
    visual_features: VisualObjectFeatures | None,
    visual_decision: VisualRouteDecision | None,
) -> RoutedDetection:
    """Добавить в YOLO-ответ объяснение fallback-классификатора без смены маршрута."""

    if visual_features is None and visual_decision is None:
        return detection

    return replace(
        detection,
        features=visual_features.to_dict() if visual_features is not None else detection.features,
        visual_decision=visual_decision.to_dict() if visual_decision is not None else detection.visual_decision,
        dimensions_mm=(
            list(visual_decision.dimensions_mm)
            if visual_decision is not None and visual_decision.dimensions_mm is not None and detection.dimensions_mm is None
            else detection.dimensions_mm
        ),
    )


def _apply_visual_priority_override(
    detection: RoutedDetection,
    visual_decision: VisualRouteDecision | None,
) -> RoutedDetection:
    """Дать габаритному запрету из визуальной ветки приоритет над semantic YOLO-классом."""

    if visual_decision is None or detection.status != "ok":
        return detection

    priority_reasons = {"dimensions_hint_out_of_range"}
    if visual_decision.reason not in priority_reasons:
        return detection

    return replace(
        detection,
        confidence=max(detection.confidence or 0.0, visual_decision.confidence),
        class_id=visual_decision.class_id,
        class_name=CLASS_NAMES[visual_decision.class_id],
        target_zone=visual_decision.target_zone,
        command=routing_command_for_zone(visual_decision.target_zone),
        reason=visual_decision.reason,
        dimensions_mm=list(visual_decision.dimensions_mm) if visual_decision.dimensions_mm is not None else detection.dimensions_mm,
        classification_source="yolo_visual_fusion",
    )
