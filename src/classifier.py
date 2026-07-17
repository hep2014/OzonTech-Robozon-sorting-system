from collections.abc import Iterable

from .config import SortingConfig
from .models import ClassificationDecision


def normalize_dimensions(dimensions: Iterable[float]) -> tuple[float, float, float]:
    """
    Привести любые три размера к float и отсортировать от большего к меньшему.
    На вход ожидаются любые три размера, на выход - (float, float, float)
    """

    values = tuple(float(value) for value in dimensions) # приводим к float все значения из итерируемого объекта dimensions
    if len(values) != 3:
        # Классификатор работает только с трехмерным габаритным ящиком.
        raise ValueError(f"Ожидалось ровно 3 измерения, получено: {len(values)}")
    if any(value <= 0 for value in values):
        # Нулевой или отрицательный размер физически невозможен для детали.
        raise ValueError(f"Все измерения должны быть положительны. Неверное значение - {values}")
    # Сортировка делает правила независимыми от того, какая ось была длиной/шириной/высотой.
    return tuple(sorted(values, reverse=True))


def dimensions_are_valid(
    dimensions: Iterable[float],
    config: SortingConfig | None = None,
) -> bool:
    """
    Проверить, помещаются ли габариты в разрешенный диапазон.
    """

    config = config or SortingConfig()
    values = normalize_dimensions(dimensions) # Приводим размеры к float

    # Минимумы и максимумы сортируются так же, как размеры объекта.
    minimums = tuple(sorted(config.min_dimensions_mm, reverse=True))
    maximums = tuple(sorted(config.max_dimensions_mm, reverse=True))

    if config.strict_dimension_limits:
        # В строгом режиме значения, равные границе, считаются неподходящими.
        # Возвращается 1 или 0 - 1 можно получить, если каждое значение из values (из трех значений)
        # помещается в необходимые размеры
        return all(
            minimum < value < maximum
            for value, minimum, maximum in zip(values, minimums, maximums)
        )

    # В нестрогом режиме границы включены в допустимый диапазон.
    # То есть фактически, здесь легче, потому что вместо строгих неравенств используются нестрогие
    return all(
        minimum <= value <= maximum
        for value, minimum, maximum in zip(values, minimums, maximums)
    )


def classify_dimensions(
    dimensions: Iterable[float],
    has_circular_section: bool,
    config: SortingConfig | None = None,
) -> ClassificationDecision:
    """
    Применить приоритет правил: сначала габариты, затем круглое сечение.
    """

    valid = dimensions_are_valid(dimensions, config=config) # Проверяем размеры на валидность

    if not valid:
        # Класс C имеет самый высокий приоритет: плохие габариты сразу выбраковывают объект.
        return ClassificationDecision(
            class_id="C",
            target_zone="C",
            reason="dimensions_out_of_range",
            is_dimension_valid=False,
        )

    if has_circular_section:
        # Класс D: габариты нормальные, но круглая/цилиндрическая форма требует доупаковки.
        return ClassificationDecision(
            class_id="D",
            target_zone="D",
            reason="circular_section_detected",
            is_dimension_valid=True,
        )

    # Класс B: объект проходит по габаритам и не похож на деталь с круглым сечением.
    return ClassificationDecision(
        class_id="B",
        target_zone="B",
        reason="dimensions_valid_and_no_circular_section",
        is_dimension_valid=True,
    )
