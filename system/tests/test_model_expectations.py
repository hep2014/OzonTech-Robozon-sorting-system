import csv
from pathlib import Path

import pytest

from system.scripts.geometry import SUPPORTED_EXTENSIONS
from system.scripts.pipeline import analyze_file


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_CLASSES_PATH = PROJECT_ROOT / "system" / "models" / "expected_classes.csv"


def load_expected_cases() -> list[dict[str, str]]:
    """Загрузить таблицу ожидаемых классов для реальных моделей проекта."""

    with EXPECTED_CLASSES_PATH.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def parse_bool(value: str) -> bool:
    """Преобразовать человекочитаемое true/false из CSV в bool для assert-ов."""

    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"Boolean value must be true or false: {value!r}")


def case_id(case: dict[str, str]) -> str:
    """Сделать короткое имя параметризованного теста из имени файла модели."""

    return f"{case['model_name']}:{case['format']}"


def test_expectations_cover_every_supported_model_file():
    # Таблица ожиданий должна покрывать все реальные STL/STP в system/models, иначе новый файл выпадет из контроля.
    expected_files = {case["file"].replace("\\", "/") for case in load_expected_cases()}
    actual_files = {
        str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        for path in (PROJECT_ROOT / "system" / "models").iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    }

    assert expected_files == actual_files


@pytest.mark.parametrize("case", load_expected_cases(), ids=case_id)
def test_real_model_matches_expected_classification(case):
    # Этот тест фиксирует контракт проекта: конкретная модель должна оставаться в ожидаемой зоне.
    model_path = PROJECT_ROOT / case["file"]
    result = analyze_file(model_path)

    assert result.processing_status == "ok"
    assert result.source_format == case["format"]
    assert result.class_id == case["expected_class"]
    assert result.target_zone == case["expected_zone"]
    assert result.reason == case["expected_reason"]
    assert result.is_dimension_valid is parse_bool(case["expect_dimension_valid"])
    assert result.has_circular_section is parse_bool(case["expect_circular_section"])
