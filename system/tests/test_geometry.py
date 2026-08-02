from pathlib import Path

import numpy as np
import trimesh

from system.scripts.config import SortingConfig
from system.scripts.geometry import analyze_geometry, contour_circularity
from system.scripts.pipeline import analyze_file, analyze_path


def export_stl(mesh: trimesh.Trimesh, path: Path) -> Path:
    """Сохранить временный mesh в STL и вернуть путь для дальнейшего анализа."""

    # В тестах создаются синтетические модели, поэтому их удобно сразу экспортировать во временную папку.
    mesh.export(path)
    return path


def test_square_contour_is_below_circle_threshold():
    # Квадрат не должен выглядеть как круг: его r_in/r_out около 0.707.
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    score, area = contour_circularity(square)
    assert area == 4.0
    assert 0.70 < score < 0.72


def test_regular_polygon_is_circular():
    # Многоугольник из 64 точек аппроксимирует круг и должен получить score почти 1.0.
    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    circle = np.column_stack([np.cos(angles), np.sin(angles)])
    score, _ = contour_circularity(circle)
    assert score > 0.99


def test_rotated_box_uses_oriented_dimensions(tmp_path):
    # Коробку специально поворачиваем, чтобы проверить OBB-габариты, а не простой axis-aligned bbox.
    mesh = trimesh.creation.box(extents=(300, 200, 100))
    rotation = trimesh.transformations.rotation_matrix(np.deg2rad(31), [0, 0, 1])
    mesh.apply_transform(rotation)
    path = export_stl(mesh, tmp_path / "rotated_box.stl")

    geometry = analyze_geometry(path)
    assert np.allclose(geometry.dimensions_mm, (300, 200, 100), atol=0.5)
    assert geometry.has_circular_section is False


def test_cylinder_has_circular_section(tmp_path):
    # У цилиндра срез поперек оси должен распознаваться как круглое сечение.
    mesh = trimesh.creation.cylinder(radius=50, height=200, sections=64)
    path = export_stl(mesh, tmp_path / "cylinder.stl")

    geometry = analyze_geometry(path)
    assert geometry.has_circular_section is True
    assert geometry.circularity_score is not None
    assert geometry.circularity_score >= 0.8


def test_pipeline_classifies_box_and_cylinder(tmp_path):
    # Pipeline должен склеивать геометрию и классификатор: коробка -> B, цилиндр -> D.
    box_path = export_stl(
        trimesh.creation.box(extents=(300, 200, 100)),
        tmp_path / "box.stl",
    )
    cylinder_path = export_stl(
        trimesh.creation.cylinder(radius=50, height=200, sections=64),
        tmp_path / "cylinder.stl",
    )

    box = analyze_file(box_path)
    cylinder = analyze_file(cylinder_path)

    assert box.class_id == "B"
    assert cylinder.class_id == "D"


def test_batch_continues_after_bad_file(tmp_path):
    # Пакетный режим не должен падать из-за одного битого STL-файла.
    export_stl(trimesh.creation.box(extents=(500, 200, 100)), tmp_path / "too_large.stl")
    # Этот файл намеренно не является валидным STL, чтобы проверить error-запись в отчете.
    (tmp_path / "broken.stl").write_text("not an stl", encoding="utf-8")
    output = tmp_path / "results"

    results = analyze_path(tmp_path, output)

    assert len(results) == 2
    assert {result.processing_status for result in results} == {"ok", "error"}
    # Даже при ошибке одного файла агрегированные отчеты должны быть созданы.
    assert (output / "summary.jsonl").exists()
    assert (output / "summary.csv").exists()
