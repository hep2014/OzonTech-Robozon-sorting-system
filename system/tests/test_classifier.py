import pytest


from system.scripts.classifier import classify_dimensions, dimensions_are_valid
from system.scripts.config import SortingConfig


def test_valid_box_goes_to_b():
    # Деталь с допустимыми габаритами и без круглого сечения должна попасть в класс B.
    result = classify_dimensions((300, 200, 200), has_circular_section=False)
    assert result.class_id == "B"
    assert result.target_zone == "B"


def test_valid_circular_object_goes_to_d():
    # Если габариты допустимы, но есть круглое сечение, объект отправляется в класс D.
    result = classify_dimensions((300, 200, 200), has_circular_section=True)
    assert result.class_id == "D"


def test_invalid_dimensions_have_priority_over_circle():
    # Неверные габариты важнее формы: даже круглый объект с плохими размерами получает класс C.
    result = classify_dimensions((500, 200, 200), has_circular_section=True)
    assert result.class_id == "C"
    assert result.reason == "dimensions_out_of_range"


@pytest.mark.parametrize(
    "dimensions",
    [
        (10, 100, 100),
        (450, 320, 320),
        (9.99, 100, 100),
        (451, 100, 100),
        (400, 321, 100),
    ],
)
def test_strict_boundary_cases_are_invalid(dimensions):
    # В строгом режиме сами границы диапазона и выход за них считаются недопустимыми.
    assert not dimensions_are_valid(dimensions)


def test_inclusive_limits_can_be_enabled():
    # При отключении strict_dimension_limits минимальная и максимальная границы становятся допустимыми.
    config = SortingConfig(strict_dimension_limits=False)
    assert dimensions_are_valid((10, 100, 100), config)
    assert dimensions_are_valid((450, 320, 320), config)
