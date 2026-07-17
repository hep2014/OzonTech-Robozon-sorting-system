from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


# Названия классов
CLASS_NAMES = {
    "B": "Подходит для сортировки",
    "C": "Не подходит для сортировки по габаритам",
    "D": "Не подходит для сортировки без доупаковки",
}


@dataclass(slots=True)
class ClassificationDecision:
    """
    Результат только логического решения классификатора.
    """
    class_id: str  # Короткий код класса: B, C или D.
    target_zone: str  # Зона, куда нужно направить объект после классификации.
    reason: str  # Машиночитаемая причина принятого решения.
    is_dimension_valid: bool  # Прошел ли объект проверку габаритов.
    @property
    def class_name(self) -> str:
        # Название вычисляется по class_id, чтобы не дублировать текст в каждом решении.
        return CLASS_NAMES[self.class_id]

@dataclass(slots=True)
class GeometryAnalysis:
    """
    Все, что удалось извлечь из 3D-геометрии до бизнес-классификации.
    """
    dimensions_mm: tuple[float, float, float]  # Отсортированные габариты модели в миллиметрах.
    has_circular_section: bool  # Найдено ли достаточно круглое сечение.
    circularity_score: float | None  # Лучший коэффициент круглотости; None, если сечения не оценивались.
    circular_axis: str | None  # Ось X/Y/Z, вдоль которой найден лучший круглый профиль.
    circular_slice_count: int  # Количество срезов по лучшей оси, прошедших порог круглотости.
    mesh_is_watertight: bool  # Замкнута ли сетка без дыр, по оценке trimesh.
    geometry_method: str  # Каким способом модель была прочитана/тесселирована.
    warnings: list[str] = field(default_factory=list)  # Некритичные предупреждения обработки.


@dataclass(slots=True)
class AnalysisResult:
    """
    Полная строка результата, готовая к записи в JSON/JSONL/CSV.
    """

    object_id: str  # Идентификатор объекта, сейчас берется из имени файла без расширения.
    source_file: str  # Исходный путь к модели, чтобы отчет можно было связать с файлом.
    source_format: str  # Расширение исходного файла без точки: stl, step, stp и т.д.
    dimensions_mm: tuple[float, float, float] | None  # Габариты или None, если обработка упала.
    is_dimension_valid: bool | None  # Результат проверки габаритов или None при ошибке.
    has_circular_section: bool | None  # Было ли найдено круглое сечение или None при ошибке.
    circularity_score: float | None  # Лучший коэффициент т.н "круглости", если его удалось посчитать.
    circular_axis: str | None  # Ось, на которой найдено лучшее круглое сечение.
    circular_slice_count: int | None  # Сколько срезов прошли порог т.н."круглости".
    class_id: str | None  # Итоговый код класса или None при ошибке обработки.
    class_name: str | None  # Русское название итогового класса или None при ошибке.
    target_zone: str | None  # Зона сортировки или None, если классификация не состоялась.
    reason: str | None  # Причина решения или специальная причина ошибки.
    mesh_is_watertight: bool | None  # Замкнута ли сетка, если модель удалось загрузить.
    geometry_method: str | None  # Метод геометрической обработки, если он был применен.
    processing_status: str  # "ok" для успешной обработки, "error" для неуспешной.
    warnings: list[str] = field(default_factory=list)  # Предупреждения, не остановившие обработку.
    error: str | None = None  # Текст исключения, если файл не удалось обработать.

    def to_dict(self) -> dict[str, Any]:
        """
        Преобразовать dataclass в обычный словарь для сериализации.
        """
        data = asdict(self)
        if data["dimensions_mm"] is not None:
            # JSON не различает tuple/list, поэтому явно делаем список для стабильного формата.
            data["dimensions_mm"] = list(data["dimensions_mm"])
        return data

    @classmethod
    def failed(cls, source: Path, error: Exception) -> "AnalysisResult":
        """
        Собрать результат-ошибку, чтобы пакетная обработка не падала целиком.
        """

        return cls(
            object_id=source.stem,
            source_file=str(source),
            source_format=source.suffix.lower().lstrip("."),
            dimensions_mm=None,
            is_dimension_valid=None,
            has_circular_section=None,
            circularity_score=None,
            circular_axis=None,
            circular_slice_count=None,
            class_id=None,
            class_name=None,
            target_zone=None,
            reason="processing_error",
            mesh_is_watertight=None,
            geometry_method=None,
            processing_status="error",
            warnings=[],
            error=f"{type(error).__name__}: {error}",
        )
