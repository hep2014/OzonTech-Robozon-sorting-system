from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import Polygon

from .config import SortingConfig
from .models import GeometryAnalysis

# Форматы файлов, которые текущий загрузчик умеет принимать на вход.
SUPPORTED_EXTENSIONS = {".stl", ".step", ".stp", ".stap"}
# Имена осей используются в отчетах и предупреждениях вместо числовых индексов 0/1/2.
AXIS_NAMES = ("X", "Y", "Z")


class GeometryLoadError(RuntimeError):
    """
    Ошибка загрузки или подготовки геометрии, понятная уровню pipeline.
    """
    pass


class OptionalDependencyError(RuntimeError):
    """
    Ошибка, когда для формата нужна необязательная библиотека, но она не установлена.
    """
    pass


def load_mesh(path: str | Path, config: SortingConfig | None = None) -> tuple[trimesh.Trimesh, str, list[str]]:
    """
    Загрузить STL/STEP и вернуть единую треугольную сетку, метод обработки и предупреждения.
    """

    config = config or SortingConfig()
    source = Path(path) # данная строка означает: источник = Преобразовать_в_путь(Путь к файлу)
    suffix = source.suffix.lower() # берем расширение и приводим его к лоу регистру

    if not source.exists():
        # Если файл не найден - выводим ошибку о том, что файл не найден
        raise FileNotFoundError(source)
    if suffix not in SUPPORTED_EXTENSIONS:
        # Неподдерживаемый формат останавливаем до попытки геометрической загрузки.
        raise GeometryLoadError(
            f"Неподдерживаемый формат '{suffix}'. Поддерживаются: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if suffix == ".stl":
        # STL читается напрямую через trimesh.
        mesh = _load_stl(source)
        method = "trimesh_stl"
        warnings = [
            "STL does not store units; coordinates were interpreted as millimeters "
            f"with scale_to_mm={config.scale_to_mm}."
        ]
    else:
        # STEP/STP сначала превращается в треугольную сетку через CadQuery.
        mesh = _load_step(source, config)
        method = "cadquery_step_tessellation"
        warnings = []

    if config.scale_to_mm != 1.0 and suffix == ".stl":
        # Масштабирование применяем только к STL, потому что STEP импортируется сразу в миллиметрах.
        mesh.apply_scale(config.scale_to_mm)

    # Scene может содержать несколько мешей; дальше алгоритм ожидает один Trimesh.
    mesh = _coerce_single_mesh(mesh)
    if mesh.is_empty or len(mesh.vertices) < 4 or len(mesh.faces) < 4:
        # Для объемной 3D-сетки нужно хотя бы несколько вершин и граней.
        raise GeometryLoadError("The model does not contain a usable triangular mesh")

    # Удаляем неиспользуемые вершины без заполнения дыр и без изменения топологии модели.
    mesh.remove_unreferenced_vertices()
    return mesh, method, warnings


def _load_stl(path: Path) -> trimesh.Trimesh | trimesh.Scene:
    """
    Прочитать STL через trimesh и завернуть низкоуровневые ошибки в GeometryLoadError.
    """
    try:
        return trimesh.load(path, force=None, process=True)
    except Exception as exc:
        raise GeometryLoadError(f"Could not load STL '{path}': {exc}") from exc


def _load_step(path: Path, config: SortingConfig) -> trimesh.Trimesh:
    """
    Импортировать STEP/STP через CadQuery и превратить CAD-форму в trimesh-сетку.
    """
    try:
        # CadQuery тяжелая необязательная зависимость, поэтому импорт остается внутри STEP-ветки.
        import cadquery as cq
    except ImportError as exc:
        raise OptionalDependencyError(
            "STEP/STP support requires CadQuery. Install the optional STEP dependency: "
            "pip install -e '.[step]' or pip install cadquery"
        ) from exc

    try:
        # unit="MM" фиксирует ожидаемые единицы измерения при чтении STEP.
        workplane = cq.importers.importStep(str(path), unit="MM")
        shape = workplane.val()
        # tessellate превращает точную CAD-геометрию в треугольники для дальнейших расчетов.
        vertices, triangles = shape.tessellate(
            config.step_linear_tolerance_mm,
            config.step_angular_tolerance_rad,
        )
        # Trimesh ожидает числовые numpy-массивы вершин и индексов граней.
        vertex_array = np.asarray([[v.x, v.y, v.z] for v in vertices], dtype=float)
        face_array = np.asarray(triangles, dtype=np.int64)
        return trimesh.Trimesh(vertices=vertex_array, faces=face_array, process=True)
    except Exception as exc:
        raise GeometryLoadError(f"Could not import STEP '{path}': {exc}") from exc


def _coerce_single_mesh(geometry: trimesh.Trimesh | trimesh.Scene) -> trimesh.Trimesh:
    """
    Привести результат загрузчика к одному Trimesh, даже если файл открылся как Scene.
    """
    if isinstance(geometry, trimesh.Trimesh):
        # Возвращаем копию, чтобы последующие трансформации не меняли исходный объект загрузчика.
        return geometry.copy()
    if isinstance(geometry, trimesh.Scene):
        # Scene может включать камеры/свет/несколько объектов; нас интересуют только меши.
        meshes = [item for item in geometry.dump() if isinstance(item, trimesh.Trimesh)]
        if not meshes:
            raise GeometryLoadError("The scene contains no mesh geometry")
        # Несколько мешей склеиваются в один, чтобы дальше считать общий габарит и сечения.
        return trimesh.util.concatenate(meshes)

    raise GeometryLoadError(f"Unexpected geometry type: {type(geometry).__name__}")


def orient_mesh(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, tuple[float, float, float]]:
    """
    Повернуть модель в систему координат ее ориентированного габаритного бокса.
    """
    try:
        # oriented_bounds находит минимальный ориентированный бокс, устойчивый к повороту детали.
        to_origin, extents = trimesh.bounds.oriented_bounds(mesh, ordered=True)
    except Exception as exc:
        raise GeometryLoadError(f"Could not calculate oriented bounding box: {exc}") from exc

    oriented = mesh.copy()
    # После transform главные оси детали совпадают с осями координат, что упрощает срезы.
    oriented.apply_transform(to_origin)
    # Размеры сортируются от большего к меньшему: классификатор не зависит от имен осей.
    dimensions = tuple(float(value) for value in sorted(extents, reverse=True))
    return oriented, dimensions


def _distance_point_to_segments(point: np.ndarray, vertices: np.ndarray) -> float:
    """
    Найти минимальное расстояние от точки до ребер замкнутого 2D-контура.
    """
    # Каждая вершина является началом ребра.
    starts = vertices
    # Следующая вершина является концом ребра; np.roll замыкает последний сегмент на первый.
    ends = np.roll(vertices, -1, axis=0)
    segment_vectors = ends - starts
    point_vectors = point - starts
    # Квадрат длины сегмента нужен для проекции точки на каждое ребро.
    denominators = np.einsum("ij,ij->i", segment_vectors, segment_vectors)
    valid = denominators > 1e-18
    if not np.any(valid):
        # Вырожденный контур без ненулевых ребер не дает осмысленного расстояния.
        return 0.0

    parameters = np.zeros(len(starts), dtype=float)
    # parameters показывает положение ближайшей точки на бесконечной прямой ребра.
    parameters[valid] = (
        np.einsum("ij,ij->i", point_vectors[valid], segment_vectors[valid])
        / denominators[valid]
    )
    # Ограничиваем проекцию реальным отрезком, а не бесконечной прямой.
    parameters = np.clip(parameters, 0.0, 1.0)
    nearest = starts + parameters[:, None] * segment_vectors
    distances = np.linalg.norm(nearest - point, axis=1)
    # Минимальное расстояние до всех ребер приближает внутренний радиус контура.
    return float(np.min(distances))


def contour_circularity(points_2d: np.ndarray, minimum_points: int = 4) -> tuple[float, float]:
    """Оценить то, насколько круглый один плоский контур, при помощи отношения r_in/r_out.

    Возвращает (коэффициент, площадь). Вписанный радиус приближается минимальным
    расстоянием от центроида до ребер, описанный радиус - максимальным расстоянием
    от центроида до вершин контура.
    """

    points = np.asarray(points_2d, dtype=float)
    if len(points) > 1 and np.allclose(points[0], points[-1]):
        # Многие контуры повторяют первую точку в конце; для Polygon это не обязательно.
        points = points[:-1]
    if len(points) < minimum_points:
        # По слишком короткому контуру нельзя надежно отличить круг от случайного ломаного профиля.
        return 0.0, 0.0

    polygon = Polygon(points)
    if not polygon.is_valid:
        # buffer(0) - стандартный способ Shapely попытаться починить самопересечения.
        polygon = polygon.buffer(0) # а помните, как мы юзали это в МТС it cup??? вот и я не помню
    if polygon.is_empty or polygon.area <= 1e-12 or polygon.geom_type != "Polygon":
        # Пустые, вырожденные и составные геометрии не участвуют в оценке круглотости.
        return 0.0, 0.0

    # Центроид выступает общей точкой для приближенных внутреннего и внешнего радиусов.
    center = np.asarray([polygon.centroid.x, polygon.centroid.y], dtype=float)
    circumradius = float(np.max(np.linalg.norm(points - center, axis=1)))
    if circumradius <= 1e-12:
        # Защита от деления на почти нулевой радиус.
        return 0.0, float(polygon.area)

    inradius = _distance_point_to_segments(center, points)
    # Для идеального круга отношение стремится к 1, для квадрата оно заметно меньше.
    coefficient = float(np.clip(inradius / circumradius, 0.0, 1.0))
    return coefficient, float(polygon.area)


def _project_contour(points_3d: np.ndarray, axis: int) -> np.ndarray:
    """Спроецировать 3D-контур среза на 2D-плоскость, отбросив ось нормали."""

    # Если режем перпендикулярно X, оставляем Y/Z; аналогично для других осей.
    keep = [index for index in range(3) if index != axis]
    return np.asarray(points_3d, dtype=float)[:, keep]


def detect_circular_sections(
    oriented_mesh: trimesh.Trimesh,
    config: SortingConfig | None = None,
) -> tuple[bool, float | None, str | None, int, list[str]]:
    """
    Найти, есть ли у ориентированной модели устойчивые круглые сечения.
    """
    config = config or SortingConfig()
    bounds = oriented_mesh.bounds
    # Протяженность по каждой оси нужна, чтобы выбирать координаты срезов по долям длины.
    axis_extents = bounds[1] - bounds[0]
    warnings: list[str] = []

    # Эти значения хранят лучший результат даже в случае, когда порог "круглости" не достигнут.
    best_score: float | None = None
    best_axis: str | None = None
    best_axis_hits = 0

    for axis in range(3):
        # Проверяем каждую ось как возможное направление цилиндрической/круглой детали.
        axis_scores: list[float] = []
        normal = np.zeros(3, dtype=float)
        normal[axis] = 1.0

        for fraction in config.slice_fractions:
            # Координата среза выбирается внутри габаритного бокса, например на 20%, 35%, 50%.
            coordinate = bounds[0, axis] + fraction * axis_extents[axis]
            origin = np.zeros(3, dtype=float)
            origin[axis] = coordinate
            try:
                # section строит пересечение меша с плоскостью.
                section = oriented_mesh.section(plane_origin=origin, plane_normal=normal)
            except Exception as exc:
                # Ошибка отдельного среза не должна рушить весь анализ модели.
                warnings.append(f"Section failed on axis {AXIS_NAMES[axis]} at {fraction:.2f}: {exc}")
                continue
            if section is None:
                # Плоскость могла не пересечь модель, особенно на сложной или дырявой сетке.
                continue

            candidates: list[tuple[float, float]] = []
            for contour_3d in section.discrete:
                # Каждый найденный 3D-контур переводим в 2D, чтобы оценить форму среза.
                contour_2d = _project_contour(np.asarray(contour_3d), axis)
                score, area = contour_circularity(
                    contour_2d,
                    minimum_points=config.minimum_contour_points,
                )
                if area > 0:
                    # Площадь нужна позже, чтобы выбрать основной внешний контур.
                    candidates.append((score, area))

            if not candidates:
                # Если на срезе нет валидных контуров, он не учитывается.
                continue

            # Берем самый большой контур, чтобы мелкие отверстия и шум не перетягивали оценку.
            score, _ = max(candidates, key=lambda item: item[1])
            axis_scores.append(score)

        # hits считает, сколько срезов по оси похожи на круг выше заданного порога.
        hits = sum(score >= config.circularity_threshold for score in axis_scores)
        axis_best = max(axis_scores, default=None)

        if axis_best is not None and (best_score is None or axis_best > best_score):
            # Запоминаем лучший результат для диагностики, даже если класс D не подтвердится.
            best_score = axis_best
            best_axis = AXIS_NAMES[axis]
            best_axis_hits = hits

        if hits >= config.minimum_circular_slices:
            # Достаточно нескольких круглых срезов по одной оси, чтобы признать круглое сечение.
            return True, axis_best, AXIS_NAMES[axis], hits, warnings

    # Если ни одна ось не прошла порог, возвращаем лучший частичный результат.
    return False, best_score, best_axis, best_axis_hits, warnings


def analyze_geometry(path: str | Path, config: SortingConfig | None = None) -> GeometryAnalysis:
    """
    Полный геометрический анализ одного файла: загрузка, габариты, круглые сечения.
    """
    config = config or SortingConfig()
    # Загружаем файл в mesh и получаем служебные предупреждения о формате/единицах.
    mesh, method, warnings = load_mesh(path, config=config)
    # Выравниваем модель по ориентированному габаритному боксу, чтобы размеры были стабильны.
    oriented_mesh, dimensions = orient_mesh(mesh)
    # Ищем круговые профили на серии срезов по всем главным осям.
    has_circle, score, axis, slice_count, section_warnings = detect_circular_sections(
        oriented_mesh,
        config=config,
    )
    # Предупреждения срезов добавляются к предупреждениям загрузчика.
    warnings.extend(section_warnings)
    # Возвращаем компактный объект с численными результатами, округленными для отчетов.
    return GeometryAnalysis(
        dimensions_mm=tuple(round(value, 3) for value in dimensions),
        has_circular_section=has_circle,
        circularity_score=None if score is None else round(score, 4),
        circular_axis=axis,
        circular_slice_count=slice_count,
        mesh_is_watertight=bool(mesh.is_watertight),
        geometry_method=method,
        warnings=warnings,
    )
