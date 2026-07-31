from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from backend.schemas import ManualAnimationRequest, StoredFileRequest
from backend.services.animation_service import run_cad_animation, run_image_animation, run_manual_animation


router = APIRouter(prefix="/api/animation", tags=["animation"])


@router.post("/cad")
def animate_cad(request: StoredFileRequest) -> dict[str, Any]:
    """Запустить PyBullet GUI-анимацию по загруженной CAD-модели."""

    return run_cad_animation(request.file_id)


@router.post("/image")
def animate_image(request: StoredFileRequest) -> dict[str, Any]:
    """Запустить PyBullet GUI-анимацию по загруженному фото."""

    return run_image_animation(request.file_id, request.object_id)


@router.post("/manual")
def animate_manual(request: ManualAnimationRequest) -> dict[str, Any]:
    """Запустить быстрый демонстрационный маршрут B/C/D без загрузки файла."""

    return run_manual_animation(request.target_zone)
