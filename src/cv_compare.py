from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class BaselineComparisonRow:
    """Одна строка сводной таблицы качества CV-подходов."""

    baseline: str
    split: str
    samples: int
    mean_iou: float | None
    median_iou: float | None
    iou_at_0_50: int | None
    iou_at_0_75: int | None
    missed: int | None
    errors: int | None
    map50: float | None = None
    map75: float | None = None
    map: float | None = None
    source: str | None = None


def read_json(path: Path) -> dict[str, Any]:
    """Прочитать JSON-файл с человекочитаемой ошибкой."""

    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def row_from_detection_summary(baseline: str, split: str, summary: dict[str, Any], source: Path) -> BaselineComparisonRow:
    """Собрать строку сравнения из summary классического bbox baseline."""

    return BaselineComparisonRow(
        baseline=baseline,
        split=split,
        samples=int(summary.get("samples", 0)),
        mean_iou=float(summary.get("mean_iou", 0.0)),
        median_iou=float(summary.get("median_iou", 0.0)),
        iou_at_0_50=int(summary.get("iou_at_0_50", 0)),
        iou_at_0_75=int(summary.get("iou_at_0_75", 0)),
        missed=int(summary.get("missed", 0)),
        errors=int(summary.get("errors", 0)),
        source=str(source),
    )


def rows_from_calibrator_summary(summary: dict[str, Any], source: Path) -> list[BaselineComparisonRow]:
    """Добавить сравнимые raw/calibrated строки из train/val/test summary калибратора."""

    rows: list[BaselineComparisonRow] = []
    for split_name, split_metrics in summary.get("by_split", {}).items():
        rows.append(
            BaselineComparisonRow(
                baseline="rgb-warm/raw-on-calibrator-split",
                split=split_name,
                samples=int(split_metrics.get("samples", 0)),
                mean_iou=float(split_metrics.get("mean_raw_iou", 0.0)),
                median_iou=float(split_metrics.get("median_raw_iou", 0.0)),
                iou_at_0_50=int(split_metrics.get("raw_iou_at_0_50", 0)),
                iou_at_0_75=int(split_metrics.get("raw_iou_at_0_75", 0)),
                missed=int(split_metrics.get("missed", 0)),
                errors=int(split_metrics.get("errors", 0)),
                source=str(source),
            )
        )
        rows.append(
            BaselineComparisonRow(
                baseline="rgb-warm-bbox-calibrator",
                split=split_name,
                samples=int(split_metrics.get("samples", 0)),
                mean_iou=float(split_metrics.get("mean_iou", 0.0)),
                median_iou=float(split_metrics.get("median_iou", 0.0)),
                iou_at_0_50=int(split_metrics.get("iou_at_0_50", 0)),
                iou_at_0_75=int(split_metrics.get("iou_at_0_75", 0)),
                missed=int(split_metrics.get("missed", 0)),
                errors=int(split_metrics.get("errors", 0)),
                source=str(source),
            )
        )
    return rows


def row_from_yolo_validation(summary: dict[str, Any], source: Path) -> BaselineComparisonRow:
    """Собрать строку из validation summary Ultralytics YOLO."""

    metrics = summary.get("metrics", {})
    return BaselineComparisonRow(
        baseline="yolo-detector",
        split=str(summary.get("split", "val")),
        samples=int(summary.get("samples", 0)),
        mean_iou=None,
        median_iou=None,
        iou_at_0_50=None,
        iou_at_0_75=None,
        missed=None,
        errors=None,
        map50=float(metrics.get("map50", 0.0)),
        map75=float(metrics.get("map75", 0.0)),
        map=float(metrics.get("map", 0.0)),
        source=str(source),
    )


def collect_comparison_rows(dataset_root: Path, yolo_summary: Path | None = None) -> list[BaselineComparisonRow]:
    """Собрать все доступные CV/DL метрики по датасету."""

    cv_root = dataset_root / "cv_baseline"
    rows: list[BaselineComparisonRow] = []

    for detector_name in ["rgb-warm", "oracle-mask"]:
        summary_path = cv_root / detector_name / "summary.json"
        if summary_path.exists():
            rows.append(row_from_detection_summary(detector_name, "all", read_json(summary_path), summary_path))

    calibrator_path = cv_root / "rgb-warm-bbox-calibrator" / "summary.json"
    if calibrator_path.exists():
        rows.extend(rows_from_calibrator_summary(read_json(calibrator_path), calibrator_path))

    if yolo_summary is not None and yolo_summary.exists():
        rows.append(row_from_yolo_validation(read_json(yolo_summary), yolo_summary))

    return rows


def write_comparison(output_dir: Path, rows: list[BaselineComparisonRow]) -> dict[str, Any]:
    """Записать JSON/CSV/Markdown со сводкой CV-подходов."""

    output_dir.mkdir(parents=True, exist_ok=True)
    data = [asdict(row) for row in rows]
    summary = {"rows": data, "count": len(data)}
    (output_dir / "comparison_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if rows:
        with (output_dir / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(asdict(rows[0]).keys()))
            writer.writeheader()
            for row in rows:
                writer.writerow(asdict(row))

    markdown = [
        "| Baseline | Split | Samples | Mean IoU | Median IoU | IoU >= 0.50 | IoU >= 0.75 | mAP50 | mAP75 | mAP |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        markdown.append(
            "| "
            + " | ".join(
                [
                    row.baseline,
                    row.split,
                    str(row.samples),
                    format_optional_float(row.mean_iou),
                    format_optional_float(row.median_iou),
                    format_optional_int(row.iou_at_0_50),
                    format_optional_int(row.iou_at_0_75),
                    format_optional_float(row.map50),
                    format_optional_float(row.map75),
                    format_optional_float(row.map),
                ]
            )
            + " |"
        )
    (output_dir / "comparison.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return summary


def format_optional_float(value: float | None) -> str:
    """Форматировать nullable float для Markdown-таблицы."""

    return "-" if value is None else f"{value:.3f}"


def format_optional_int(value: int | None) -> str:
    """Форматировать nullable int для Markdown-таблицы."""

    return "-" if value is None else str(value)
