"""MVP сортировки STL/STEP-моделей по габаритам и круглым сечениям."""

# Публичная функция для классификации уже готового набора габаритов.
from .scripts.classifier import classify_dimensions


def __getattr__(name: str):
    """Лениво загрузить тяжелый CAD-пайплайн только при прямом обращении к нему."""

    if name in {"analyze_file", "analyze_path"}:
        # Геометрический pipeline тянет trimesh/CadQuery; CV/YOLO-модулям эти зависимости не нужны.
        from .scripts.pipeline import analyze_file, analyze_path

        return {"analyze_file": analyze_file, "analyze_path": analyze_path}[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Явно задаем публичный API пакета, чтобы импорт со звездочкой не вытаскивал внутренние детали.
__all__ = ["analyze_file", "analyze_path", "classify_dimensions"]
