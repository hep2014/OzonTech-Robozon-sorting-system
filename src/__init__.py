"""MVP сортировки STL/STEP-моделей по габаритам и круглым сечениям."""

# Публичная функция для классификации уже готового набора габаритов.
from .classifier import classify_dimensions
# Публичные функции высокого уровня: обработать один файл или целую папку моделей.
from .pipeline import analyze_file, analyze_path

# Явно задаем публичный API пакета, чтобы импорт со звездочкой не вытаскивал внутренние детали.
__all__ = ["analyze_file", "analyze_path", "classify_dimensions"]
