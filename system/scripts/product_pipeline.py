from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .cv_baseline import detect_visual_features_from_rgb
from .cv_inference import infer_with_rgb_detector, infer_with_yolo_detector, load_expected_class_index
from .config import SortingConfig
from .geometry import SUPPORTED_EXTENSIONS
from .models import AnalysisResult
from .pipeline import analyze_file
from ..simulation.config import SimulationConfig
from ..simulation.contracts import InferenceResult
from ..simulation.runner import run_simulation


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "system" / "config" / "pipeline.json"
SUPPORTED_IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


def load_product_config(path: Path | None = None) -> dict[str, Any]:
    """Загрузить единый JSON-конфиг продукта."""

    config_path = path or DEFAULT_CONFIG_PATH
    return json.loads(config_path.read_text(encoding="utf-8"))


def save_product_config(config: dict[str, Any], path: Path | None = None) -> dict[str, Any]:
    """Сохранить JSON-конфиг продукта и вернуть перечитанное значение."""

    config_path = path or DEFAULT_CONFIG_PATH
    _write_json(config_path, config)
    return load_product_config(config_path)


def run_model_pipeline(model_path: str | Path, product_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Выполнить основной сценарий: CAD-модель -> классификация -> симуляция."""

    config = product_config or load_product_config()
    source = _project_path(model_path)
    if not source.exists():
        raise FileNotFoundError(source)
    if source.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Неподдерживаемый формат модели: {source.suffix}")

    run_id, run_dir = _create_run_directory(config, source.stem)
    analysis = analyze_file(source, config=_sorting_config(config), catch_errors=True)
    inference_payload = analysis_to_inference(analysis, config)
    simulation = _run_simulation_for_payload(inference_payload, config, run_dir)

    run = _run_payload(
        run_id=run_id,
        source_type="model",
        run_dir=run_dir,
        analysis=analysis.to_dict(),
        inference=inference_payload,
        simulation=simulation,
        source={"model_path": _display_path(source)},
    )
    _write_json(run_dir / "run.json", run)
    return run


def run_manual_simulation(inference_payload: dict[str, Any], product_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Запустить симуляцию по уже готовому inference JSON из панели управления."""

    config = product_config or load_product_config()
    inference = InferenceResult.from_dict(inference_payload)
    run_id, run_dir = _create_run_directory(config, inference.object_id)
    simulation = _run_simulation_for_payload(inference.to_dict(), config, run_dir)

    run = _run_payload(
        run_id=run_id,
        source_type="manual_simulation",
        run_dir=run_dir,
        analysis=None,
        inference=inference.to_dict(),
        simulation=simulation,
        source={"object_id": inference.object_id},
    )
    _write_json(run_dir / "run.json", run)
    return run


def run_image_pipeline(
    image_path: str | Path,
    *,
    object_id: str | None = None,
    product_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Выполнить сценарий по изображению: фото -> CV-классификация -> команда -> симуляция."""

    config = product_config or load_product_config()
    source = _project_path(image_path)
    if not source.exists():
        raise FileNotFoundError(source)
    if source.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Неподдерживаемый формат изображения: {source.suffix}")

    detection = _infer_image_detection(source, object_id, config)
    inference_payload = routed_detection_to_inference(detection.to_dict())
    run_id, run_dir = _create_run_directory(config, detection.object_id or source.stem)
    simulation = _run_simulation_for_payload(inference_payload, config, run_dir)

    run = _run_payload(
        run_id=run_id,
        source_type="image",
        run_dir=run_dir,
        analysis=None,
        inference=inference_payload,
        simulation=simulation,
        source={"image_path": _display_path(source), "object_id_hint": object_id},
    )
    _write_json(run_dir / "run.json", run)
    return run


def analysis_to_inference(analysis: AnalysisResult, product_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Перевести результат rule-based классификатора в контракт исполнительной части."""

    config = product_config or load_product_config()
    is_ok = analysis.processing_status == "ok"
    return {
        "object_id": analysis.object_id,
        "source_file": analysis.source_file,
        "class_id": analysis.class_id,
        "class_name": analysis.class_name,
        "target_zone": analysis.target_zone,
        "command": _routing_command_for_zone(analysis.target_zone, config),
        "status": "ok" if is_ok else "error",
        "reason": analysis.reason,
        "bbox": None,
        "confidence": 1.0 if is_ok else None,
        "dimensions_mm": list(analysis.dimensions_mm) if analysis.dimensions_mm is not None else None,
        "warnings": list(analysis.warnings),
        "error": analysis.error,
    }


def routed_detection_to_inference(detection: dict[str, Any]) -> dict[str, Any]:
    """Перевести результат CV-детектора в единый inference JSON для симуляции."""

    status = str(detection.get("status", "error"))
    confidence = detection.get("confidence")
    if status == "ok" and confidence is None:
        # Классический RGB baseline не оценивает confidence, но успешная детекция считается уверенной.
        confidence = 1.0

    return {
        "object_id": detection.get("object_id") or Path(str(detection.get("image_file", "image"))).stem,
        "image_file": detection.get("image_file"),
        "class_id": detection.get("class_id"),
        "class_name": detection.get("class_name"),
        "target_zone": detection.get("target_zone"),
        "command": detection.get("command", "manual_review"),
        "status": status,
        "reason": detection.get("reason"),
        "bbox": detection.get("bbox"),
        "confidence": confidence,
        "dimensions_mm": detection.get("dimensions_mm"),
        "visual_features": detection.get("features"),
        "visual_decision": detection.get("visual_decision"),
        "classification_source": detection.get("classification_source"),
        "error": detection.get("error"),
    }


def _infer_image_detection(image_path: Path, object_id: str | None, config: dict[str, Any]):
    """Получить CV-решение: сначала YOLO по изображению, затем fallback по визуальным признакам."""

    cv_settings = config.get("cv", {})
    visual_features = detect_visual_features_from_rgb(image_path)
    if cv_settings.get("detector") == "yolo_object":
        weights = _project_path(str(cv_settings.get("yolo_weights", "")))
        if weights.exists():
            try:
                class_mode = str(cv_settings.get("yolo_class_mode", "object"))
                if class_mode not in {"object", "zone", "product"}:
                    class_mode = "object"
                detection = infer_with_yolo_detector(
                    image_file=image_path,
                    weights=weights,
                    expected_index=load_expected_class_index(_project_path(config["paths"]["expected_classes"])),
                    class_mode=class_mode,
                    imgsz=int(cv_settings.get("yolo_imgsz", 640)),
                    confidence=float(cv_settings.get("yolo_confidence", 0.45)),
                    device=cv_settings.get("yolo_device"),
                    object_hint=object_id,
                    visual_features=visual_features,
                    sorting_config=_sorting_config(config),
                )
                if detection.status == "ok" and detection.class_id in {"B", "C", "D"}:
                    return detection
            except Exception:
                # Если YOLO недоступен на машине оператора, продукт все равно строит маршрут через visual baseline.
                pass

    return infer_with_rgb_detector(
        image_file=image_path,
        object_id=object_id,
        sorting_config=_sorting_config(config),
        visual_features=visual_features,
    )


def _run_simulation_for_payload(inference_payload: dict[str, Any], config: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    """Валидировать inference payload и сохранить артефакты симуляции рядом с run.json."""

    inference = InferenceResult.from_dict(inference_payload)
    result = run_simulation(
        inference=inference,
        config=_simulation_config(config),
        output_dir=run_dir / "simulation",
        save_events=bool(config["simulation"].get("save_events", True)),
        save_trajectory=bool(config["simulation"].get("save_trajectory", True)),
    )
    return result.to_dict()


def _run_payload(
    *,
    run_id: str,
    source_type: str,
    run_dir: Path,
    analysis: dict[str, Any] | None,
    inference: dict[str, Any],
    simulation: dict[str, Any],
    source: dict[str, Any],
) -> dict[str, Any]:
    """Собрать единый JSON запуска для frontend, API и последующего отчета."""

    return {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_type": source_type,
        "source": source,
        "analysis": analysis,
        "inference": inference,
        "simulation": simulation,
        "artifacts": {
            "run_dir": str(run_dir),
            "simulation_dir": str(run_dir / "simulation"),
        },
    }


def _sorting_config(config: dict[str, Any]) -> SortingConfig:
    """Собрать SortingConfig из продуктового JSON без дублирования значений в коде."""

    base = SortingConfig()
    settings = config.get("classification", {})
    return SortingConfig(
        min_dimensions_mm=_tuple3(settings.get("min_dimensions_mm"), base.min_dimensions_mm),
        max_dimensions_mm=_tuple3(settings.get("max_dimensions_mm"), base.max_dimensions_mm),
        strict_dimension_limits=bool(settings.get("strict_dimension_limits", base.strict_dimension_limits)),
        circularity_threshold=float(settings.get("circularity_threshold", base.circularity_threshold)),
        slice_fractions=base.slice_fractions,
        minimum_circular_slices=base.minimum_circular_slices,
        minimum_contour_points=base.minimum_contour_points,
        scale_to_mm=base.scale_to_mm,
        step_linear_tolerance_mm=base.step_linear_tolerance_mm,
        step_angular_tolerance_rad=base.step_angular_tolerance_rad,
    )


def _simulation_config(config: dict[str, Any]) -> SimulationConfig:
    """Собрать параметры цифровой симуляции из единого конфига."""

    settings = config.get("simulation", {})
    return SimulationConfig(
        mode=settings.get("mode", "gui"),
        seed=int(settings.get("seed", 42)),
        max_seconds=float(settings.get("max_seconds", 10.0)),
        confidence_threshold=float(settings.get("confidence_threshold", 0.5)),
        realtime=bool(settings.get("realtime", False)),
        gui_linger_seconds=float(settings.get("gui_linger_seconds", 2.0)),
    )


def _routing_command_for_zone(target_zone: str | None, config: dict[str, Any]) -> str:
    """Вернуть команду исполнительной части для целевой зоны."""

    if target_zone is None:
        return "manual_review"
    return str(config.get("routing", {}).get(target_zone, "manual_review"))


def _create_run_directory(config: dict[str, Any], label: str) -> tuple[str, Path]:
    """Создать уникальную папку запуска внутри backend/runs."""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    digest = hashlib.sha1(f"{timestamp}:{label}".encode("utf-8")).hexdigest()[:8]
    slug = _safe_slug(label)
    run_id = f"{timestamp}_{slug}_{digest}" if slug else f"{timestamp}_{digest}"
    run_dir = _runs_root(config) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_id, run_dir


def _runs_root(config: dict[str, Any]) -> Path:
    """Получить корневую папку артефактов запусков продукта."""

    return _project_path(config["paths"]["runs_dir"])


def _project_path(value: str | Path) -> Path:
    """Разрешить относительный путь от корня проекта."""

    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _display_path(path: Path) -> str:
    """Показать путь относительно проекта, если файл находится внутри репозитория."""

    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def _tuple3(value: Any, fallback: tuple[float, float, float]) -> tuple[float, float, float]:
    """Проверить и привести список из трех чисел к tuple."""

    if not isinstance(value, list) or len(value) != 3:
        return fallback
    return float(value[0]), float(value[1]), float(value[2])


def _safe_slug(value: str) -> str:
    """Сделать короткий ASCII-фрагмент для имени папки запуска."""

    characters = [character.lower() if character.isascii() and character.isalnum() else "_" for character in value]
    slug = "".join(characters).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug[:32]


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """Записать JSON атомарно, чтобы frontend не прочитал файл в середине записи."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
