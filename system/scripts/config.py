from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SortingConfig:
    """
    Настройки правил сортировки и численных допусков
    """

    # Минимально допустимые габариты детали в миллиметрах: длина, ширина, высота.
    min_dimensions_mm: tuple[float, float, float] = (10.0, 10.0, 10.0)
    # Максимально допустимые габариты детали в миллиметрах: длина, ширина, высота.
    max_dimensions_mm: tuple[float, float, float] = (450.0, 320.0, 320.0)

    # True означает строгие границы: размер должен быть больше минимума и меньше максимума.
    strict_dimension_limits: bool = True

    # Порог "похожести на круг": чем ближе к 1.0, тем сечение круглее.
    circularity_threshold: float = 0.8
    # Доли длины оси, в которых модель будет разрезаться плоскостями для поиска круглых сечений.
    slice_fractions: tuple[float, ...] = (0.2, 0.35, 0.5, 0.65, 0.8)
    # Сколько срезов по одной оси должно быть круглыми, чтобы считать объект круглым.
    minimum_circular_slices: int = 2
    # Минимальное число точек контура, чтобы по нему вообще имело смысл оценивать окружность.
    minimum_contour_points: int = 4

    # Единицы измерения считаются миллиметрами
    scale_to_mm: float = 1.0

    # Линейная точность разбиения STEP-модели на треугольники через CadQuery.
    step_linear_tolerance_mm: float = 0.1
    # Угловая точность разбиения STEP-модели на треугольники через CadQuery.
    step_angular_tolerance_rad: float = 0.1
