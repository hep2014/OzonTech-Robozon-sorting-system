from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from system.cv_baseline import (
    BoundingBox,
    bbox_from_manifest_row,
    bbox_iou,
    center_distance,
    detect_bbox_from_rgb,
    resolve_manifest_path,
)


FEATURE_NAMES = [
    "x_min",
    "y_min",
    "x_max",
    "y_max",
    "width",
    "height",
    "center_x",
    "center_y",
    "area",
    "aspect_ratio",
    "bias",
]


@dataclass(frozen=True, slots=True)
class SplitConfig:
    """Настройки детерминированного train/val/test-разреза."""

    train_ratio: float = 0.70
    val_ratio: float = 0.15
    seed: int = 42


@dataclass(frozen=True, slots=True)
class BBoxCalibrationModel:
    """Линейная модель, которая исправляет bbox простого RGB-детектора."""

    image_width: int
    image_height: int
    ridge_alpha: float
    detector: str
    weights: list[list[float]]
    feature_names: list[str]

    @property
    def image_size(self) -> tuple[int, int]:
        # Размер изображения нужен для нормализации координат bbox.
        return (self.image_width, self.image_height)

    def predict(self, raw_bbox: BoundingBox) -> BoundingBox:
        # На вход идет bbox от классического detector, на выходе bbox в координатах исходного изображения.
        features = bbox_to_feature_vector(raw_bbox, self.image_size)
        predicted = features @ np.asarray(self.weights, dtype=np.float64)
        return bbox_from_normalized(predicted, self.image_size)

    def to_json_dict(self) -> dict[str, Any]:
        # JSON-модель маленькая, поэтому ее удобно хранить рядом с summary без бинарного формата.
        return {
            "model_type": "linear_bbox_calibrator",
            "detector": self.detector,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "ridge_alpha": self.ridge_alpha,
            "feature_names": self.feature_names,
            "weights": self.weights,
        }


@dataclass(frozen=True, slots=True)
class CalibratedSampleDetection:
    """Одна строка оценки обучаемого bbox baseline."""

    sample_id: str
    object_id: str
    class_id: str
    target_zone: str
    split: str
    gt_bbox: list[int]
    raw_bbox: list[int] | None
    predicted_bbox: list[int] | None
    raw_iou: float
    iou: float
    center_error_px: float | None
    status: str
    error: str | None = None


def infer_image_size(rows: Iterable[dict[str, str]], *, blender_root: Path) -> tuple[int, int]:
    """Взять размер RGB-кадра по первой строке manifest."""

    for row in rows:
        image_path = resolve_manifest_path(blender_root, row["rgb_file"])
        with Image.open(image_path) as image:
            return image.size

    raise ValueError("Cannot infer image size from an empty manifest.")


def split_rows_by_object(
    rows: Iterable[dict[str, str]],
    config: SplitConfig | None = None,
) -> dict[str, list[dict[str, str]]]:
    """Разбить manifest так, чтобы каждый object_id по возможности попал во все split."""

    config = config or SplitConfig()
    grouped_rows: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped_rows.setdefault(row["object_id"], []).append(row)

    rng = random.Random(config.seed)
    splits: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}

    for _, group in sorted(grouped_rows.items()):
        shuffled = sorted(group, key=lambda item: item["sample_id"])
        rng.shuffle(shuffled)
        group_size = len(shuffled)

        if group_size == 1:
            train_count, val_count = 1, 0
        elif group_size == 2:
            train_count, val_count = 1, 0
        else:
            train_count = max(1, min(group_size - 2, int(group_size * config.train_ratio)))
            val_count = max(1, min(group_size - train_count - 1, int(group_size * config.val_ratio)))

        splits["train"].extend(shuffled[:train_count])
        splits["val"].extend(shuffled[train_count : train_count + val_count])
        splits["test"].extend(shuffled[train_count + val_count :])

    for split_name in splits:
        splits[split_name] = sorted(splits[split_name], key=lambda item: item["sample_id"])

    return splits


def normalize_bbox(bbox: BoundingBox, image_size: tuple[int, int]) -> np.ndarray:
    """Перевести bbox из пикселей в диапазон 0..1."""

    image_width, image_height = image_size
    return np.asarray(
        [
            bbox.x_min / image_width,
            bbox.y_min / image_height,
            bbox.x_max / image_width,
            bbox.y_max / image_height,
        ],
        dtype=np.float64,
    )


def bbox_to_feature_vector(bbox: BoundingBox, image_size: tuple[int, int]) -> np.ndarray:
    """Собрать компактные признаки из bbox классического detector."""

    x_min, y_min, x_max, y_max = normalize_bbox(bbox, image_size)
    width = max(0.0, x_max - x_min)
    height = max(0.0, y_max - y_min)
    center_x = (x_min + x_max) / 2.0
    center_y = (y_min + y_max) / 2.0
    area = width * height
    aspect_ratio = width / max(height, 1e-6)
    return np.asarray(
        [x_min, y_min, x_max, y_max, width, height, center_x, center_y, area, aspect_ratio, 1.0],
        dtype=np.float64,
    )


def bbox_from_normalized(values: np.ndarray, image_size: tuple[int, int]) -> BoundingBox:
    """Вернуть валидный bbox в пикселях после regression-предсказания."""

    image_width, image_height = image_size
    clipped = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    x_min_norm = min(float(clipped[0]), float(clipped[2]))
    y_min_norm = min(float(clipped[1]), float(clipped[3]))
    x_max_norm = max(float(clipped[0]), float(clipped[2]))
    y_max_norm = max(float(clipped[1]), float(clipped[3]))

    x_min = max(0, min(image_width - 1, int(round(x_min_norm * image_width))))
    y_min = max(0, min(image_height - 1, int(round(y_min_norm * image_height))))
    x_max = max(x_min + 1, min(image_width, int(round(x_max_norm * image_width))))
    y_max = max(y_min + 1, min(image_height, int(round(y_max_norm * image_height))))
    return BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def fit_linear_calibrator(
    feature_matrix: np.ndarray,
    targets: np.ndarray,
    *,
    ridge_alpha: float,
    penalize_bias: bool = False,
) -> np.ndarray:
    """Обучить ridge-регрессию для координат bbox."""

    if feature_matrix.ndim != 2:
        raise ValueError("feature_matrix must be a 2D array.")
    if targets.ndim != 2 or targets.shape[1] != 4:
        raise ValueError("targets must be a 2D array with four bbox coordinates.")
    if len(feature_matrix) == 0:
        raise ValueError("Cannot train bbox calibrator on an empty dataset.")

    regularization = np.eye(feature_matrix.shape[1], dtype=np.float64) * ridge_alpha
    if not penalize_bias:
        regularization[-1, -1] = 0.0

    return np.linalg.solve(
        feature_matrix.T @ feature_matrix + regularization,
        feature_matrix.T @ targets,
    )


def detect_raw_bbox(
    row: dict[str, str],
    *,
    blender_root: Path,
    detector: str,
    cache: dict[str, BoundingBox | None] | None = None,
) -> BoundingBox | None:
    """Получить bbox базового detector с опциональным cache по sample_id."""

    sample_id = row["sample_id"]
    if cache is not None and sample_id in cache:
        return cache[sample_id]

    if detector != "rgb-warm":
        raise ValueError(f"Unsupported raw detector: {detector}")

    raw_bbox = detect_bbox_from_rgb(resolve_manifest_path(blender_root, row["rgb_file"]))
    if cache is not None:
        cache[sample_id] = raw_bbox
    return raw_bbox


def fit_bbox_calibrator(
    rows: Iterable[dict[str, str]],
    *,
    blender_root: Path,
    image_size: tuple[int, int],
    detector: str,
    ridge_alpha: float,
    raw_bbox_cache: dict[str, BoundingBox | None] | None = None,
) -> BBoxCalibrationModel:
    """Собрать raw bbox на train split и обучить калибратор."""

    if detector != "rgb-warm":
        raise ValueError(f"Unsupported trainable detector: {detector}")

    features: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for row in rows:
        raw_bbox = detect_raw_bbox(
            row,
            blender_root=blender_root,
            detector=detector,
            cache=raw_bbox_cache,
        )
        if raw_bbox is None:
            continue

        gt_bbox = bbox_from_manifest_row(row)
        features.append(bbox_to_feature_vector(raw_bbox, image_size))
        targets.append(normalize_bbox(gt_bbox, image_size))

    weights = fit_linear_calibrator(
        np.vstack(features),
        np.vstack(targets),
        ridge_alpha=ridge_alpha,
    )
    return BBoxCalibrationModel(
        image_width=image_size[0],
        image_height=image_size[1],
        ridge_alpha=ridge_alpha,
        detector=detector,
        weights=weights.tolist(),
        feature_names=list(FEATURE_NAMES),
    )


def evaluate_calibrated_rows(
    rows: Iterable[dict[str, str]],
    *,
    split: str,
    blender_root: Path,
    model: BBoxCalibrationModel,
    raw_bbox_cache: dict[str, BoundingBox | None] | None = None,
) -> list[CalibratedSampleDetection]:
    """Оценить калиброванный bbox baseline на выбранном split."""

    detections: list[CalibratedSampleDetection] = []
    for row in rows:
        gt_bbox = bbox_from_manifest_row(row)
        try:
            raw_bbox = detect_raw_bbox(
                row,
                blender_root=blender_root,
                detector=model.detector,
                cache=raw_bbox_cache,
            )
            if raw_bbox is None:
                detections.append(
                    CalibratedSampleDetection(
                        sample_id=row["sample_id"],
                        object_id=row["object_id"],
                        class_id=row["class_id"],
                        target_zone=row["target_zone"],
                        split=split,
                        gt_bbox=gt_bbox.to_list(),
                        raw_bbox=None,
                        predicted_bbox=None,
                        raw_iou=0.0,
                        iou=0.0,
                        center_error_px=None,
                        status="missed",
                    )
                )
                continue

            predicted_bbox = model.predict(raw_bbox)
            detections.append(
                CalibratedSampleDetection(
                    sample_id=row["sample_id"],
                    object_id=row["object_id"],
                    class_id=row["class_id"],
                    target_zone=row["target_zone"],
                    split=split,
                    gt_bbox=gt_bbox.to_list(),
                    raw_bbox=raw_bbox.to_list(),
                    predicted_bbox=predicted_bbox.to_list(),
                    raw_iou=round(bbox_iou(gt_bbox, raw_bbox), 6),
                    iou=round(bbox_iou(gt_bbox, predicted_bbox), 6),
                    center_error_px=round(center_distance(gt_bbox, predicted_bbox) or 0.0, 6),
                    status="ok",
                )
            )
        except Exception as exc:
            detections.append(
                CalibratedSampleDetection(
                    sample_id=row["sample_id"],
                    object_id=row["object_id"],
                    class_id=row["class_id"],
                    target_zone=row["target_zone"],
                    split=split,
                    gt_bbox=gt_bbox.to_list(),
                    raw_bbox=None,
                    predicted_bbox=None,
                    raw_iou=0.0,
                    iou=0.0,
                    center_error_px=None,
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    return detections


def summarize_calibrated_detections(detections: list[CalibratedSampleDetection]) -> dict[str, Any]:
    """Собрать метрики обучаемого bbox baseline."""

    def mean(values: list[float]) -> float:
        return 0.0 if not values else float(sum(values) / len(values))

    def median(values: list[float]) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return float(ordered[middle])
        return float((ordered[middle - 1] + ordered[middle]) / 2.0)

    def summarize_subset(subset: list[CalibratedSampleDetection]) -> dict[str, Any]:
        iou_values = [item.iou for item in subset]
        raw_iou_values = [item.raw_iou for item in subset]
        center_errors = [item.center_error_px for item in subset if item.center_error_px is not None]
        return {
            "samples": len(subset),
            "mean_iou": round(mean(iou_values), 6),
            "median_iou": round(median(iou_values), 6),
            "mean_raw_iou": round(mean(raw_iou_values), 6),
            "median_raw_iou": round(median(raw_iou_values), 6),
            "mean_center_error_px": round(mean(center_errors), 6),
            "median_center_error_px": round(median(center_errors), 6),
            "iou_at_0_50": sum(value >= 0.50 for value in iou_values),
            "iou_at_0_75": sum(value >= 0.75 for value in iou_values),
            "raw_iou_at_0_50": sum(value >= 0.50 for value in raw_iou_values),
            "raw_iou_at_0_75": sum(value >= 0.75 for value in raw_iou_values),
            "missed": sum(item.status == "missed" for item in subset),
            "errors": sum(item.status == "error" for item in subset),
        }

    by_split = {
        split: summarize_subset([item for item in detections if item.split == split])
        for split in ["train", "val", "test"]
    }
    test_detections = [item for item in detections if item.split == "test"]
    by_object = {
        object_id: summarize_subset([item for item in test_detections if item.object_id == object_id])
        for object_id in sorted({item.object_id for item in test_detections})
    }
    return {
        "baseline": "rgb-warm-bbox-calibrator",
        "samples": len(detections),
        "by_split": by_split,
        "test_by_object": by_object,
    }


def write_calibrated_evaluation(
    output_dir: Path,
    *,
    model: BBoxCalibrationModel,
    detections: list[CalibratedSampleDetection],
    summary: dict[str, Any],
) -> None:
    """Записать модель, summary и построчные предсказания."""

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "model.json").write_text(
        json.dumps(model.to_json_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    rows = [asdict(item) for item in detections]
    if not rows:
        return

    fieldnames = list(rows[0].keys())
    with (output_dir / "detections.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            row = dict(row)
            row["gt_bbox"] = json.dumps(row["gt_bbox"], ensure_ascii=False)
            row["raw_bbox"] = json.dumps(row["raw_bbox"], ensure_ascii=False)
            row["predicted_bbox"] = json.dumps(row["predicted_bbox"], ensure_ascii=False)
            writer.writerow(row)
