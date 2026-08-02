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
    strip_max_width_fraction: float = 0.14
    contrast_border_fraction: float = 0.05
    contrast_distance_threshold: float = 32.0
    saturation_margin: float = 10.0
    luminance_distance_threshold: float = 24.0


@dataclass(frozen=True, slots=True)
class VisualObjectFeatures:
    """Признаки найденного на изображении объекта для визуальной классификации маршрута."""

    bbox: BoundingBox
    image_size: tuple[int, int]
    mask_area_px: int
    area_ratio: float
    bbox_area_ratio: float
    width_ratio: float
    height_ratio: float
    min_extent_ratio: float
    max_extent_ratio: float
    aspect_ratio: float
    fill_ratio: float
    circularity: float
    elongation: float
    centroid_x_ratio: float = 0.5
    centroid_y_ratio: float = 0.5
    edge_touch_fraction: float = 0.0
    mean_rgb: tuple[float, float, float] | None = None
    background_rgb: tuple[float, float, float] | None = None
    background_distance_mean: float | None = None
    background_distance_p90: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Вернуть признаки в JSON-ready формате для run.json и отладки решений."""

        data = asdict(self)
        data["bbox"] = self.bbox.to_list()
        data["image_size"] = list(self.image_size)
        return data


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


def _border_pixels(image_rgb: np.ndarray, config: RGBWarmDetectorConfig) -> np.ndarray:
    """Взять пиксели рамки кадра, которые служат оценкой фонового цвета."""

    height, width, _channels = image_rgb.shape
    border = max(2, int(round(min(height, width) * config.contrast_border_fraction)))
    return np.concatenate(
        [
            image_rgb[:border, :, :].reshape(-1, 3),
            image_rgb[-border:, :, :].reshape(-1, 3),
            image_rgb[:, :border, :].reshape(-1, 3),
            image_rgb[:, -border:, :].reshape(-1, 3),
        ],
        axis=0,
    )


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


def rgb_contrast_foreground_mask(
    image_rgb: np.ndarray,
    config: RGBWarmDetectorConfig | None = None,
) -> np.ndarray:
    """Выделить объект любого цвета, если он заметно отличается от фона по краям кадра."""

    config = config or RGBWarmDetectorConfig()
    image = np.asarray(image_rgb, dtype=np.float32)
    border_pixels = _border_pixels(image, config)
    background = np.median(border_pixels, axis=0)
    distance = np.linalg.norm(image - background, axis=2)
    border_distance = np.linalg.norm(border_pixels - background, axis=1)
    border_median = float(np.median(border_distance))
    border_mad = float(np.median(np.abs(border_distance - border_median)))
    adaptive_threshold = max(
        config.contrast_distance_threshold,
        border_median + 4.0 * max(border_mad, 1.0),
        float(np.percentile(border_distance, 95) * 1.35),
    )

    mask = distance >= adaptive_threshold
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3), dtype=bool))
    mask = ndimage.binary_closing(mask, structure=np.ones((5, 5), dtype=bool))
    return np.asarray(mask, dtype=bool)


def rgb_saturation_foreground_mask(
    image_rgb: np.ndarray,
    config: RGBWarmDetectorConfig | None = None,
) -> np.ndarray:
    """Выделить цветной или светлотно отличающийся объект относительно спокойного фона."""

    config = config or RGBWarmDetectorConfig()
    image = np.asarray(image_rgb, dtype=np.float32)
    border_pixels = _border_pixels(image, config)

    channel_max = image.max(axis=2)
    channel_min = image.min(axis=2)
    saturation = channel_max - channel_min
    luminance = image.mean(axis=2)

    border_saturation = border_pixels.max(axis=1) - border_pixels.min(axis=1)
    border_luminance = border_pixels.mean(axis=1)
    saturation_threshold = max(
        float(np.percentile(border_saturation, 92) + config.saturation_margin),
        float(np.median(border_saturation) + config.saturation_margin * 1.5),
    )
    luminance_threshold = max(
        config.luminance_distance_threshold,
        float(np.std(border_luminance) * 2.5),
    )

    mask = (saturation >= saturation_threshold) | (np.abs(luminance - float(np.median(border_luminance))) >= luminance_threshold)
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3), dtype=bool))
    mask = ndimage.binary_closing(mask, structure=np.ones((5, 5), dtype=bool))
    return np.asarray(mask, dtype=bool)


def rgb_foreground_mask(
    image_rgb: np.ndarray,
    config: RGBWarmDetectorConfig | None = None,
) -> np.ndarray:
    """Объединить специализированный warm-detector и общий detector по контрасту с фоном."""

    config = config or RGBWarmDetectorConfig()
    warm_mask = rgb_warm_foreground_mask(image_rgb, config=config)
    contrast_mask = rgb_contrast_foreground_mask(image_rgb, config=config)
    saturation_mask = rgb_saturation_foreground_mask(image_rgb, config=config)
    return np.asarray(warm_mask | contrast_mask | saturation_mask, dtype=bool)


def largest_component_mask(
    mask: np.ndarray,
    config: RGBWarmDetectorConfig | None = None,
) -> np.ndarray | None:
    """Вернуть маску крупнейшей компоненты, отфильтровав шум и служебные полосы сцены."""

    config = config or RGBWarmDetectorConfig()
    labels, _ = ndimage.label(mask)
    slices = ndimage.find_objects(labels)
    image_height, image_width = mask.shape
    image_center = (image_width / 2.0, image_height / 2.0)
    max_center_distance = max(1.0, math.hypot(image_center[0], image_center[1]))
    candidates: list[tuple[float, int, int]] = []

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
        strip_width_limit = max(config.strip_max_width_px, int(round(image_width * config.strip_max_width_fraction)))
        if bbox.height >= image_height * config.strip_height_fraction and bbox.width <= strip_width_limit:
            continue

        center_x, center_y = bbox.center
        center_distance_ratio = math.hypot(center_x - image_center[0], center_y - image_center[1]) / max_center_distance
        center_bonus = 1.0 - min(1.0, center_distance_ratio)
        edge_touch = _edge_touch_fraction_for_bbox(bbox, image_width=image_width, image_height=image_height)
        edge_penalty = 0.45 if edge_touch >= 0.35 else 1.0
        score = area * (0.75 + 0.25 * center_bonus) * edge_penalty
        candidates.append((score, area, index))

    if not candidates:
        return None

    _score, _area, best_index = max(candidates, key=lambda item: (item[0], item[1]))
    return np.asarray(labels == best_index, dtype=bool)


def largest_component_bbox(
    mask: np.ndarray,
    config: RGBWarmDetectorConfig | None = None,
) -> BoundingBox | None:
    """Найти крупнейшую осмысленную компоненту foreground-маски."""

    component = largest_component_mask(mask, config=config)
    if component is None:
        return None

    return bbox_from_binary_mask(component)


def visual_features_from_mask(component_mask: np.ndarray, image_rgb: np.ndarray | None = None) -> VisualObjectFeatures | None:
    """Посчитать shape/size признаки по уже выделенной компоненте объекта."""

    bbox = bbox_from_binary_mask(component_mask)
    if bbox is None:
        return None

    image_height, image_width = component_mask.shape
    image_area = max(1, image_width * image_height)
    mask_area_px = int(component_mask.sum())
    bbox_area = max(1, bbox.area)
    width_ratio = bbox.width / image_width
    height_ratio = bbox.height / image_height
    fill_ratio = mask_area_px / bbox_area
    perimeter = _mask_perimeter(component_mask)

    coordinates = np.column_stack(np.nonzero(component_mask)).astype(np.float64)
    centroid_y = float(coordinates[:, 0].mean()) if len(coordinates) else image_height / 2.0
    centroid_x = float(coordinates[:, 1].mean()) if len(coordinates) else image_width / 2.0
    elongation = 1.0
    if len(coordinates) > 2:
        covariance = np.cov(coordinates, rowvar=False)
        eigenvalues = np.linalg.eigvalsh(covariance)
        elongation = float(math.sqrt(max(eigenvalues) / max(min(eigenvalues), 1e-9)))

    mean_rgb, background_rgb, distance_mean, distance_p90 = _color_features(component_mask, image_rgb)

    return VisualObjectFeatures(
        bbox=bbox,
        image_size=(image_width, image_height),
        mask_area_px=mask_area_px,
        area_ratio=mask_area_px / image_area,
        bbox_area_ratio=bbox_area / image_area,
        width_ratio=width_ratio,
        height_ratio=height_ratio,
        min_extent_ratio=min(width_ratio, height_ratio),
        max_extent_ratio=max(width_ratio, height_ratio),
        aspect_ratio=bbox.width / max(bbox.height, 1),
        fill_ratio=fill_ratio,
        circularity=0.0 if perimeter <= 0 else float(4.0 * math.pi * mask_area_px / (perimeter * perimeter)),
        elongation=elongation,
        centroid_x_ratio=centroid_x / image_width,
        centroid_y_ratio=centroid_y / image_height,
        edge_touch_fraction=_edge_touch_fraction(component_mask),
        mean_rgb=mean_rgb,
        background_rgb=background_rgb,
        background_distance_mean=distance_mean,
        background_distance_p90=distance_p90,
    )


def detect_bbox_from_rgb(
    image_path: Path,
    config: RGBWarmDetectorConfig | None = None,
) -> BoundingBox | None:
    """Найти bbox объекта на RGB-изображении warm-color baseline."""

    image = np.asarray(Image.open(image_path).convert("RGB"))
    mask = rgb_foreground_mask(image, config=config)
    return largest_component_bbox(mask, config=config)


def detect_visual_features_from_rgb(
    image_path: Path,
    config: RGBWarmDetectorConfig | None = None,
) -> VisualObjectFeatures | None:
    """Найти объект на RGB-кадре и вернуть признаки, достаточные для visual baseline."""

    image = np.asarray(Image.open(image_path).convert("RGB"))
    mask = rgb_foreground_mask(image, config=config)
    component = largest_component_mask(mask, config=config)
    if component is None:
        return None
    return visual_features_from_mask(component, image_rgb=image)


def _mask_perimeter(mask: np.ndarray) -> int:
    """Оценить периметр компоненты через пиксели границы."""

    eroded = ndimage.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool))
    boundary = np.logical_and(mask, ~eroded)
    return int(boundary.sum())


def _edge_touch_fraction(mask: np.ndarray) -> float:
    """Оценить, насколько компонент касается границ кадра."""

    edge_pixels = int(mask[0, :].sum() + mask[-1, :].sum() + mask[:, 0].sum() + mask[:, -1].sum())
    return float(edge_pixels / max(1, _mask_perimeter(mask)))


def _edge_touch_fraction_for_bbox(bbox: BoundingBox, *, image_width: int, image_height: int) -> float:
    """Быстрая оценка касания края по bbox до построения полной компонентной статистики."""

    touches = 0
    if bbox.x_min <= 0:
        touches += bbox.height
    if bbox.x_max >= image_width:
        touches += bbox.height
    if bbox.y_min <= 0:
        touches += bbox.width
    if bbox.y_max >= image_height:
        touches += bbox.width
    perimeter = max(1, 2 * bbox.width + 2 * bbox.height)
    return float(touches / perimeter)


def _color_features(
    component_mask: np.ndarray,
    image_rgb: np.ndarray | None,
) -> tuple[tuple[float, float, float] | None, tuple[float, float, float] | None, float | None, float | None]:
    """Посчитать цвет объекта и его отличие от фона для объяснения CV-решения."""

    if image_rgb is None:
        return None, None, None, None

    image = np.asarray(image_rgb, dtype=np.float32)
    config = RGBWarmDetectorConfig()
    pixels = image[component_mask]
    if len(pixels) == 0:
        return None, None, None, None

    mean_rgb = tuple(float(value) for value in pixels.mean(axis=0))
    background = np.median(_border_pixels(image, config), axis=0)
    distance = np.linalg.norm(pixels - background, axis=1)
    return (
        mean_rgb,
        tuple(float(value) for value in background),
        float(distance.mean()),
        float(np.percentile(distance, 90)),
    )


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
    """Разрешить путь из manifest: относительные пути считаются от папки system/blender_dataset."""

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
