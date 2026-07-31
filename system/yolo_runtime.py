from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from system.cv_baseline import BoundingBox


@dataclass(frozen=True, slots=True)
class YoloDetection:
    """Один bbox, полученный от Ultralytics YOLO."""

    class_index: int
    class_name: str
    confidence: float
    bbox: BoundingBox


def ultralytics_available() -> bool:
    """Проверить доступность YOLO-рантайма без тяжелого импорта на старте проекта."""

    try:
        import ultralytics  # noqa: F401
    except Exception:
        return False
    return True


def import_yolo_class() -> Any:
    """Импортировать YOLO-класс и дать понятную ошибку, если runtime не установлен."""

    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError(
            "Ultralytics runtime is not installed. Install product dependencies with "
            "`python -m pip install -e .`."
        ) from exc
    return YOLO


@lru_cache(maxsize=2)
def load_yolo_detector(weights: str) -> Any:
    """Загрузить YOLO один раз на процесс, чтобы повторные фото-запуски не читали веса заново."""

    YOLO = import_yolo_class()
    return YOLO(weights)


def train_yolo_detector(
    *,
    data_yaml: Path,
    model: str,
    project: Path,
    name: str,
    epochs: int,
    imgsz: int,
    batch: int,
    device: str | None,
    workers: int,
    seed: int,
    patience: int,
) -> dict[str, Any]:
    """Запустить обучение Ultralytics YOLO на подготовленном data.yaml."""

    YOLO = import_yolo_class()
    project = project.resolve()
    detector = YOLO(model)
    train_result = detector.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=workers,
        seed=seed,
        patience=patience,
        project=str(project),
        name=name,
        exist_ok=True,
    )
    save_dir = Path(getattr(train_result, "save_dir", project / name)).resolve()
    best_weights = save_dir / "weights" / "best.pt"
    last_weights = save_dir / "weights" / "last.pt"
    results_csv = save_dir / "results.csv"
    summary = {
        "runtime": "ultralytics",
        "data_yaml": str(data_yaml),
        "model": model,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "workers": workers,
        "seed": seed,
        "patience": patience,
        "save_dir": str(save_dir),
        "best_weights": str(best_weights) if best_weights.exists() else None,
        "last_weights": str(last_weights) if last_weights.exists() else None,
        "results_csv": str(results_csv) if results_csv.exists() else None,
        "final_metrics": read_last_yolo_results_row(results_csv) if results_csv.exists() else None,
    }
    (save_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def validate_yolo_detector(
    *,
    weights: Path,
    data_yaml: Path,
    imgsz: int,
    batch: int,
    device: str | None,
    split: str,
) -> dict[str, Any]:
    """Запустить YOLO validation и сохранить основные метрики."""

    detector = load_yolo_detector(str(weights))
    metrics = detector.val(
        data=str(data_yaml),
        imgsz=imgsz,
        batch=batch,
        device=device,
        split=split,
    )
    box = getattr(metrics, "box", None)
    summary = {
        "runtime": "ultralytics",
        "weights": str(weights),
        "data_yaml": str(data_yaml),
        "split": split,
        "samples": count_yolo_split_images(data_yaml, split),
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "metrics": {
            "map50": float(getattr(box, "map50", 0.0)) if box is not None else 0.0,
            "map75": float(getattr(box, "map75", 0.0)) if box is not None else 0.0,
            "map": float(getattr(box, "map", 0.0)) if box is not None else 0.0,
        },
    }
    output_path = weights.resolve().parent.parent / f"validation_{split}_summary.json"
    output_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary["output_path"] = str(output_path)
    return summary


def count_yolo_split_images(data_yaml: Path, split: str) -> int:
    """Посчитать изображения в train/val/test split без зависимости от YAML-парсера."""

    values: dict[str, str] = {}
    for raw_line in data_yaml.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue

        key, value = line.split(":", 1)
        values[key.strip()] = value.strip().strip("'\"")

    root = Path(values.get("path", data_yaml.parent))
    split_value = values.get(split)
    if not split_value:
        return 0

    split_path = Path(split_value)
    if not split_path.is_absolute():
        split_path = root / split_path
    if not split_path.exists():
        return 0

    return sum(1 for path in split_path.iterdir() if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"})


def read_last_yolo_results_row(path: Path) -> dict[str, float] | None:
    """Прочитать последнюю строку Ultralytics results.csv с метриками обучения."""

    if not path.exists():
        return None

    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return None

    result: dict[str, float] = {}
    for key, value in rows[-1].items():
        try:
            result[key.strip()] = float(value)
        except (TypeError, ValueError):
            continue
    return result


def predict_yolo_detections(
    *,
    weights: Path,
    image_path: Path,
    imgsz: int,
    confidence: float,
    device: str | None = None,
) -> list[YoloDetection]:
    """Получить bbox-предсказания YOLO для одного изображения."""

    detector = load_yolo_detector(str(weights))
    results = detector.predict(
        source=str(image_path),
        imgsz=imgsz,
        conf=confidence,
        device=device,
        verbose=False,
    )
    detections: list[YoloDetection] = []
    if not results:
        return detections

    result = results[0]
    names = getattr(result, "names", {}) or {}
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return detections

    for box in boxes:
        xyxy = [int(round(value)) for value in box.xyxy[0].tolist()]
        class_index = int(box.cls[0].item())
        detections.append(
            YoloDetection(
                class_index=class_index,
                class_name=str(names.get(class_index, class_index)),
                confidence=float(box.conf[0].item()),
                bbox=BoundingBox(x_min=xyxy[0], y_min=xyxy[1], x_max=xyxy[2], y_max=xyxy[3]),
            )
        )

    return sorted(detections, key=lambda item: item.confidence, reverse=True)


def yolo_detections_to_dicts(detections: list[YoloDetection]) -> list[dict[str, Any]]:
    """Сериализовать YOLO detections в JSON-friendly список."""

    rows = []
    for detection in detections:
        row = asdict(detection)
        row["bbox"] = detection.bbox.to_list()
        rows.append(row)
    return rows
