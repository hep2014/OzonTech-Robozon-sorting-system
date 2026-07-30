from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image
from scipy import ndimage


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Прямоугольник в пикселях: x_max/y_max считаются правой и нижней невключительной границей."""

    x_min: int
    y_min: int
    x_max: int
    y_max: int

    @property
    def width(self) -> int:
        # Ширина нужна для фильтрации вырожденных детекций и расчета площади.
        return max(0, self.x_max - self.x_min)

    @property
    def height(self) -> int:
        # Высота считается в той же системе координат, что и Blender annotation.
        return max(0, self.y_max - self.y_min)

    @property
    def area(self) -> int:
        # Площадь используется в IoU и выборе крупнейшего connected component.
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        # Центр bbox помогает оценивать ошибку положения объекта.
        return ((self.x_min + self.x_max) / 2.0, (self.y_min + self.y_max) / 2.0)

    def to_list(self) -> list[int]:
        # JSON/CSV проще хранить как массив из четырех чисел.
        return [self.x_min, self.y_min, self.x_max, self.y_max]


@dataclass(frozen=True, slots=True)
class RGBWarmDetectorConfig:
    """Параметры простого RGB-детектора под текущий синтетический материал объектов."""

    min_red: int = 105
    max_red: int = 248
    min_red_minus_blue: int = 16
    min_red_minus_green: int = -2
    min_green_minus_blue: int = 2
    min_channel_spread: int = 18
    min_component_area: int = 20
    min_component_width: int = 3
    min_component_height: int = 3
    strip_height_fraction: float = 0.75
    strip_max_width_px: int = 80


@dataclass(frozen=True, slots=True)
class SampleDetection:
    """Одна строка оценки baseline относительно annotation из Blender."""

    sample_id: str
    object_id: str
    class_id: str
    target_zone: str
    gt_bbox: list[int]
    predicted_bbox: list[int] | None
    iou: float
    center_error_px: float | None
    status: str
    error: str | None = None


def bbox_from_binary_mask(mask: np.ndarray) -> BoundingBox | None:
    """Построить bbox по всем ненулевым пикселям бинарной маски."""

    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None

    return BoundingBox(
        x_min=int(xs.min()),
        y_min=int(ys.min()),
        x_max=int(xs.max()) + 1,
        y_max=int(ys.max()) + 1,
    )


def bbox_iou(left: BoundingBox | None, right: BoundingBox | None) -> float:
    """Посчитать intersection over union для двух bbox."""

    if left is None or right is None:
        return 0.0

    x_min = max(left.x_min, right.x_min)
    y_min = max(left.y_min, right.y_min)
    x_max = min(left.x_max, right.x_max)
    y_max = min(left.y_max, right.y_max)
    intersection = max(0, x_max - x_min) * max(0, y_max - y_min)
    union = left.area + right.area - intersection
    if union <= 0:
        return 0.0

    return float(intersection / union)


def center_distance(left: BoundingBox | None, right: BoundingBox | None) -> float | None:
    """Посчитать расстояние между центрами bbox в пикселях."""

    if left is None or right is None:
        return None

    left_x, left_y = left.center
    right_x, right_y = right.center
    return float(math.hypot(left_x - right_x, left_y - right_y))


def rgb_warm_foreground_mask(
    image_rgb: np.ndarray,
    config: RGBWarmDetectorConfig | None = None,
) -> np.ndarray:
    """Выделить теплый объект на синтетическом RGB-рендере простыми порогами по цвету."""

    config = config or RGBWarmDetectorConfig()
    image = np.asarray(image_rgb, dtype=np.int16)
    red = image[..., 0]
    green = image[..., 1]
    blue = image[..., 2]
    channel_max = image.max(axis=2)
    channel_min = image.min(axis=2)

    mask = (
        (red >= config.min_red)
        & (red <= config.max_red)
        & ((red - blue) >= config.min_red_minus_blue)
        & ((red - green) >= config.min_red_minus_green)
        & ((green - blue) >= config.min_green_minus_blue)
        & ((channel_max - channel_min) >= config.min_channel_spread)
    )
    # Opening убирает одиночные шумовые пиксели, closing склеивает небольшие разрывы на поверхности модели.
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3), dtype=bool))
    mask = ndimage.binary_closing(mask, structure=np.ones((5, 5), dtype=bool))
    return np.asarray(mask, dtype=bool)


def largest_component_bbox(
    mask: np.ndarray,
    config: RGBWarmDetectorConfig | None = None,
) -> BoundingBox | None:
    """Найти крупнейшую осмысленную компоненту foreground-маски."""

    config = config or RGBWarmDetectorConfig()
    labels, _ = ndimage.label(mask)
    slices = ndimage.find_objects(labels)
    image_height, _ = mask.shape
    candidates: list[tuple[int, BoundingBox]] = []

    for index, item_slice in enumerate(slices, start=1):
        if item_slice is None:
            continue

        y_slice, x_slice = item_slice
        component = labels[item_slice] == index
        area = int(component.sum())
        bbox = BoundingBox(
            x_min=int(x_slice.start),
            y_min=int(y_slice.start),
            x_max=int(x_slice.stop),
            y_max=int(y_slice.stop),
        )
        if area < config.min_component_area:
            continue
        if bbox.width < config.min_component_width or bbox.height < config.min_component_height:
            continue
        # На сцене есть две высокие теплые боковые полосы конвейера; они узкие и почти на всю высоту кадра.
        if bbox.height >= image_height * config.strip_height_fraction and bbox.width <= config.strip_max_width_px:
            continue

        candidates.append((area, bbox))

    if not candidates:
        return None

    return max(candidates, key=lambda item: item[0])[1]


def detect_bbox_from_rgb(
    image_path: Path,
    config: RGBWarmDetectorConfig | None = None,
) -> BoundingBox | None:
    """Найти bbox объекта на RGB-изображении warm-color baseline."""

    image = np.asarray(Image.open(image_path).convert("RGB"))
    mask = rgb_warm_foreground_mask(image, config=config)
    return largest_component_bbox(mask, config=config)


def detect_bbox_from_mask(mask_path: Path) -> BoundingBox | None:
    """Найти bbox по готовой бинарной mask; это oracle-baseline для проверки датасета."""

    mask = np.asarray(Image.open(mask_path).convert("L")) > 127
    return bbox_from_binary_mask(mask)


def bbox_from_manifest_row(row: dict[str, str]) -> BoundingBox:
    """Прочитать annotation bbox из строки manifest.csv."""

    return BoundingBox(
        x_min=int(float(row["bbox_x_min"])),
        y_min=int(float(row["bbox_y_min"])),
        x_max=int(float(row["bbox_x_max"])),
        y_max=int(float(row["bbox_y_max"])),
    )


def resolve_manifest_path(blender_root: Path, value: str) -> Path:
    """Разрешить путь из manifest: относительные пути считаются от папки blender_dataset."""

    path = Path(value)
    if path.is_absolute():
        return path

    return (blender_root / path).resolve()


def load_manifest_rows(dataset_root: Path, *, limit: int | None = None) -> list[dict[str, str]]:
    """Загрузить строки manifest.csv из папки датасета."""

    manifest_path = dataset_root / "manifest.csv"
    with manifest_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    if limit is not None:
        return rows[:limit]

    return rows


def evaluate_rows(
    rows: Iterable[dict[str, str]],
    *,
    blender_root: Path,
    detector: str,
    config: RGBWarmDetectorConfig | None = None,
) -> list[SampleDetection]:
    """Оценить выбранный detector на строках manifest."""

    detections: list[SampleDetection] = []
    for row in rows:
        gt_bbox = bbox_from_manifest_row(row)
        try:
            if detector == "rgb-warm":
                prediction = detect_bbox_from_rgb(
                    resolve_manifest_path(blender_root, row["rgb_file"]),
                    config=config,
                )
            elif detector == "oracle-mask":
                prediction = detect_bbox_from_mask(
                    resolve_manifest_path(blender_root, row["mask_file"]),
                )
            else:
                raise ValueError(f"Unknown detector: {detector}")

            overlap = bbox_iou(gt_bbox, prediction)
            detections.append(
                SampleDetection(
                    sample_id=row["sample_id"],
                    object_id=row["object_id"],
                    class_id=row["class_id"],
                    target_zone=row["target_zone"],
                    gt_bbox=gt_bbox.to_list(),
                    predicted_bbox=None if prediction is None else prediction.to_list(),
                    iou=round(overlap, 6),
                    center_error_px=None if prediction is None else round(center_distance(gt_bbox, prediction) or 0.0, 6),
                    status="missed" if prediction is None else "ok",
                )
            )
        except Exception as exc:
            detections.append(
                SampleDetection(
                    sample_id=row["sample_id"],
                    object_id=row["object_id"],
                    class_id=row["class_id"],
                    target_zone=row["target_zone"],
                    gt_bbox=gt_bbox.to_list(),
                    predicted_bbox=None,
                    iou=0.0,
                    center_error_px=None,
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    return detections


def summarize_detections(detections: list[SampleDetection], *, detector: str) -> dict[str, Any]:
    """Собрать агрегированные метрики baseline."""

    iou_values = [item.iou for item in detections]
    center_errors = [item.center_error_px for item in detections if item.center_error_px is not None]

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

    object_metrics = {}
    for object_id in sorted({item.object_id for item in detections}):
        subset = [item for item in detections if item.object_id == object_id]
        subset_iou = [item.iou for item in subset]
        object_metrics[object_id] = {
            "samples": len(subset),
            "mean_iou": round(mean(subset_iou), 6),
            "median_iou": round(median(subset_iou), 6),
            "iou_at_0_50": sum(value >= 0.50 for value in subset_iou),
            "iou_at_0_75": sum(value >= 0.75 for value in subset_iou),
            "missed": sum(item.status == "missed" for item in subset),
            "errors": sum(item.status == "error" for item in subset),
        }

    return {
        "detector": detector,
        "samples": len(detections),
        "mean_iou": round(mean(iou_values), 6),
        "median_iou": round(median(iou_values), 6),
        "mean_center_error_px": round(mean(center_errors), 6),
        "median_center_error_px": round(median(center_errors), 6),
        "iou_at_0_50": sum(value >= 0.50 for value in iou_values),
        "iou_at_0_75": sum(value >= 0.75 for value in iou_values),
        "missed": sum(item.status == "missed" for item in detections),
        "errors": sum(item.status == "error" for item in detections),
        "by_object": object_metrics,
    }


def write_evaluation(output_dir: Path, detections: list[SampleDetection], summary: dict[str, Any]) -> None:
    """Записать summary.json и detections.csv."""

    output_dir.mkdir(parents=True, exist_ok=True)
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
            row["predicted_bbox"] = json.dumps(row["predicted_bbox"], ensure_ascii=False)
            writer.writerow(row)
