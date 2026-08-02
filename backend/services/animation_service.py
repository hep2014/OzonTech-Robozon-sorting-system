from __future__ import annotations

from typing import Any, Literal

from fastapi import HTTPException

from system.scripts.product_pipeline import run_image_pipeline, run_manual_simulation, run_model_pipeline

from .config_service import animation_config
from .storage_service import resolve_stored_file


def run_cad_animation(file_id: str) -> dict[str, Any]:
    """Запустить PyBullet GUI-анимацию по загруженной CAD-модели."""

    config = animation_config()
    path = resolve_stored_file("cad", file_id, config)
    try:
        return run_model_pipeline(path, config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def run_image_animation(file_id: str, object_id: str | None = None) -> dict[str, Any]:
    """Запустить PyBullet GUI-анимацию по загруженному фото."""

    config = animation_config()
    path = resolve_stored_file("images", file_id, config)
    try:
        return run_image_pipeline(path, object_id=object_id or None, product_config=config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def run_manual_animation(target_zone: Literal["B", "C", "D"]) -> dict[str, Any]:
    """Запустить внутренний диагностический маршрут без входного файла."""

    payload = {
        "object_id": f"manual_zone_{target_zone.lower()}",
        "class_id": target_zone,
        "target_zone": target_zone,
        "command": f"route_to_zone_{target_zone.lower()}",
        "status": "ok",
        "bbox": None,
        "confidence": 1.0,
        "dimensions_mm": [300.0, 200.0, 200.0] if target_zone != "D" else [220.0, 220.0, 260.0],
    }
    return run_manual_simulation(payload, animation_config())
