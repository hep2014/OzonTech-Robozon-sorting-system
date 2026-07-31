from __future__ import annotations

import csv
import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Literal

from PIL import Image

from system.cv_baseline import BoundingBox, bbox_from_manifest_row, resolve_manifest_path
from system.cv_learning_baseline import SplitConfig, split_rows_by_object


ClassMode = Literal["product", "object", "zone"]
CopyMode = Literal["hardlink", "copy"]


@dataclass(frozen=True, slots=True)
class YoloClassMap:
    """Соответствие исходной строки manifest и числового класса YOLO."""

    mode: ClassMode
    names: list[str]
    index_by_name: dict[str, int]


@dataclass(frozen=True, slots=True)
class YoloExportRecord:
    """Одна экспортированная пара image/label для YOLO-датасета."""

    sample_id: str
    split: str
    source_rgb_file: str
    image_file: str
    label_file: str
    yolo_class_index: int
    yolo_class_name: str
    bbox_xyxy: list[int]
    yolo_bbox_xywh: list[float]


def yolo_class_name(row: dict[str, str], mode: ClassMode) -> str:
    """Выбрать, что именно YOLO должен предсказывать как class id."""

    if mode == "product":
        return "product"
    if mode == "object":
        return row["object_id"]
    if mode == "zone":
        return row["target_zone"] or row["class_id"]
    raise ValueError(f"Unsupported YOLO class mode: {mode}")


def build_yolo_class_map(rows: Iterable[dict[str, str]], mode: ClassMode) -> YoloClassMap:
    """Построить стабильный class map для YOLO labels."""

    names = sorted({yolo_class_name(row, mode) for row in rows})
    if not names:
        raise ValueError("Cannot build YOLO class map from an empty dataset.")
    return YoloClassMap(
        mode=mode,
        names=names,
        index_by_name={name: index for index, name in enumerate(names)},
    )


def bbox_to_yolo_xywh(bbox: BoundingBox, image_size: tuple[int, int]) -> list[float]:
    """Перевести pixel bbox xyxy в YOLO cx cy w h, нормированные в диапазон 0..1."""

    image_width, image_height = image_size
    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"Invalid image size: {image_size}")

    x_center = ((bbox.x_min + bbox.x_max) / 2.0) / image_width
    y_center = ((bbox.y_min + bbox.y_max) / 2.0) / image_height
    width = bbox.width / image_width
    height = bbox.height / image_height
    values = [x_center, y_center, width, height]
    return [round(max(0.0, min(1.0, value)), 6) for value in values]


def image_size_for_row(row: dict[str, str], *, blender_root: Path) -> tuple[int, int]:
    """Прочитать размер RGB-файла для корректной нормализации bbox."""

    image_path = resolve_manifest_path(blender_root, row["rgb_file"])
    with Image.open(image_path) as image:
        return image.size


def copy_or_link_file(source: Path, destination: Path, mode: CopyMode) -> str:
    """Перенести изображение в YOLO-структуру через hardlink или copy."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()

    if mode == "copy":
        shutil.copy2(source, destination)
        return "copy"

    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy_fallback"


def write_yolo_data_yaml(output_dir: Path, class_map: YoloClassMap) -> None:
    """Записать data.yaml в формате, который понимает Ultralytics YOLO."""

    yaml_lines = [
        f"path: {output_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    for index, name in enumerate(class_map.names):
        yaml_lines.append(f"  {index}: {json.dumps(name, ensure_ascii=False)}")

    (output_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")


def write_export_records(output_dir: Path, records: list[YoloExportRecord]) -> None:
    """Сохранить mapping CSV, чтобы можно было вернуться от YOLO-файла к исходному sample."""

    rows = [asdict(record) for record in records]
    if not rows:
        return

    with (output_dir / "export_manifest.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            row = dict(row)
            row["bbox_xyxy"] = json.dumps(row["bbox_xyxy"], ensure_ascii=False)
            row["yolo_bbox_xywh"] = json.dumps(row["yolo_bbox_xywh"], ensure_ascii=False)
            writer.writerow(row)


def export_yolo_dataset(
    rows: Iterable[dict[str, str]],
    *,
    blender_root: Path,
    output_dir: Path,
    class_mode: ClassMode = "product",
    copy_mode: CopyMode = "hardlink",
    split_config: SplitConfig | None = None,
) -> dict[str, Any]:
    """Экспортировать Blender manifest в YOLO detection dataset."""

    source_rows = [row for row in rows if row.get("status", "ok") == "ok"]
    splits = split_rows_by_object(source_rows, split_config or SplitConfig())
    class_map = build_yolo_class_map(source_rows, class_mode)
    records: list[YoloExportRecord] = []
    link_modes: dict[str, int] = {}

    for split_name in ["train", "val", "test"]:
        for split_index, row in enumerate(splits[split_name]):
            source_image = resolve_manifest_path(blender_root, row["rgb_file"])
            image_size = image_size_for_row(row, blender_root=blender_root)
            gt_bbox = bbox_from_manifest_row(row)
            class_name = yolo_class_name(row, class_mode)
            class_index = class_map.index_by_name[class_name]
            exported_stem = f"{split_name}_{split_index:06d}"
            image_destination = output_dir / "images" / split_name / f"{exported_stem}{source_image.suffix.lower()}"
            label_destination = output_dir / "labels" / split_name / f"{exported_stem}.txt"
            actual_copy_mode = copy_or_link_file(source_image, image_destination, copy_mode)
            link_modes[actual_copy_mode] = link_modes.get(actual_copy_mode, 0) + 1

            yolo_bbox = bbox_to_yolo_xywh(gt_bbox, image_size)
            label_destination.parent.mkdir(parents=True, exist_ok=True)
            label_destination.write_text(
                f"{class_index} {yolo_bbox[0]:.6f} {yolo_bbox[1]:.6f} {yolo_bbox[2]:.6f} {yolo_bbox[3]:.6f}\n",
                encoding="utf-8",
            )

            records.append(
                YoloExportRecord(
                    sample_id=row["sample_id"],
                    split=split_name,
                    source_rgb_file=str(source_image),
                    image_file=str(image_destination),
                    label_file=str(label_destination),
                    yolo_class_index=class_index,
                    yolo_class_name=class_name,
                    bbox_xyxy=gt_bbox.to_list(),
                    yolo_bbox_xywh=yolo_bbox,
                )
            )

    write_yolo_data_yaml(output_dir, class_map)
    write_export_records(output_dir, records)
    summary = {
        "format": "yolo-detection",
        "class_mode": class_mode,
        "copy_mode": copy_mode,
        "actual_copy_modes": link_modes,
        "classes": class_map.names,
        "class_count": len(class_map.names),
        "samples": len(records),
        "by_split": {
            split_name: {
                "samples": sum(record.split == split_name for record in records),
                "images_dir": str(output_dir / "images" / split_name),
                "labels_dir": str(output_dir / "labels" / split_name),
            }
            for split_name in ["train", "val", "test"]
        },
        "output_dir": str(output_dir),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
