import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

from .classifier import classify_dimensions
from .config import SortingConfig
from .geometry import SUPPORTED_EXTENSIONS, analyze_geometry
from .models import AnalysisResult


def analyze_file(
    path: str | Path,
    config: SortingConfig | None = None,
    *,
    catch_errors: bool = False,
) -> AnalysisResult:
    """
    Проанализировать один файл модели и вернуть готовый результат классификации."""

    config = config or SortingConfig()
    source = Path(path)

    try:
        # Сначала извлекаем геометрию: габариты, круглые сечения и технические предупреждения.
        geometry = analyze_geometry(source, config=config)
        # Затем применяем бизнес-правила классификации к уже посчитанной геометрии.
        decision = classify_dimensions(
            geometry.dimensions_mm,
            geometry.has_circular_section,
            config=config,
        )
        # AnalysisResult объединяет исходные данные, геометрию и итоговое решение в одну запись.
        return AnalysisResult(
            object_id=source.stem,
            source_file=str(source),
            source_format=source.suffix.lower().lstrip("."),
            dimensions_mm=geometry.dimensions_mm,
            is_dimension_valid=decision.is_dimension_valid,
            has_circular_section=geometry.has_circular_section,
            circularity_score=geometry.circularity_score,
            circular_axis=geometry.circular_axis,
            circular_slice_count=geometry.circular_slice_count,
            class_id=decision.class_id,
            class_name=decision.class_name,
            target_zone=decision.target_zone,
            reason=decision.reason,
            mesh_is_watertight=geometry.mesh_is_watertight,
            geometry_method=geometry.geometry_method,
            processing_status="ok",
            warnings=geometry.warnings,
            error=None,
        )
    except Exception as exc:
        if catch_errors:
            # В пакетном режиме ошибка одного файла превращается в строку отчета, а не в падение.
            return AnalysisResult.failed(source, exc)
        # В одиночном режиме исключение пробрасывается наружу, чтобы вызывающий код увидел проблему.
        raise


def discover_models(path: str | Path, recursive: bool = True) -> list[Path]:
    """
    Найти все поддерживаемые модели в файле или папке.
    """
    source = Path(path)
    if source.is_file():
        # Если передан конкретный файл, возвращаем его как единственный кандидат.
        return [source]
    if not source.is_dir():
        # Путь должен быть либо файлом, либо папкой с моделями.
        raise FileNotFoundError(source)
    # rglob ищет во вложенных папках, glob - только на первом уровне.
    iterator: Iterable[Path] = source.rglob("*") if recursive else source.glob("*")
    return sorted(
        # Фильтруем только реальные файлы с расширениями, которые умеет читать geometry.py.
        item for item in iterator if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def _result_filename(source: Path) -> str:
    """
    Сделать стабильное имя JSON-отчета для конкретного исходного файла.
    """
    # Хеш полного пути защищает от конфликта двух файлов с одинаковым именем в разных папках.
    digest = hashlib.sha1(str(source.resolve()).encode("utf-8")).hexdigest()[:8]
    return f"{source.stem}__{digest}.json"


def write_batch_results(results: list[AnalysisResult], output_dir: str | Path) -> None:
    """
    Записать результаты пачки в отдельные JSON, общий JSONL и общий CSV.
    """

    destination = Path(output_dir)
    # Папка результатов создается автоматически, включая отсутствующих родителей.
    destination.mkdir(parents=True, exist_ok=True)

    for result in results:
        source = Path(result.source_file)
        result_path = destination / _result_filename(source)
        # На каждый объект пишется отдельный JSON.
        result_path.write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    jsonl_path = destination / "summary.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as stream:
        for result in results:
            # JSONL удобен для потоковой обработки: одна модель - одна строка.
            stream.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")

    csv_path = destination / "summary.csv"
    rows = [result.to_dict() for result in results]
    if rows:
        # Поля CSV берутся из первого результата, так как все AnalysisResult имеют одинаковую форму.
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
            # utf-8-sig помогает Excel корректно открыть русский текст в CSV.
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                csv_row = dict(row)
                # Сложные поля упаковываются в JSON-строки, чтобы поместиться в одну CSV-ячейку.
                csv_row["dimensions_mm"] = json.dumps(csv_row["dimensions_mm"], ensure_ascii=False)
                csv_row["warnings"] = json.dumps(csv_row["warnings"], ensure_ascii=False)
                writer.writerow(csv_row)


def analyze_path(
    path: str | Path,
    output_dir: str | Path,
    config: SortingConfig | None = None,
    *,
    recursive: bool = True,
) -> list[AnalysisResult]:
    """
    Проанализировать файл/папку и сразу записать пакетные отчеты.
    """

    config = config or SortingConfig()
    # Сначала собираем список поддерживаемых моделей.
    files = discover_models(path, recursive=recursive)
    # В пакетном режиме ошибки отдельных файлов сохраняются в результатах.
    results = [analyze_file(item, config=config, catch_errors=True) for item in files]
    # После анализа пишем все форматы отчетности.
    write_batch_results(results, output_dir)
    return results
