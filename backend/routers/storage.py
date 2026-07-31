from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, File, UploadFile
from fastapi.responses import FileResponse

from backend.services.storage_service import resolve_stored_file, save_cad_upload, save_image_upload, storage_snapshot


router = APIRouter(prefix="/api/storage", tags=["storage"])


@router.get("")
def storage() -> dict[str, Any]:
    """Показать файлы, которые пользователь уже загрузил в продукт."""

    return storage_snapshot()


@router.get("/{kind}/{file_id}")
def storage_file(kind: Literal["cad", "images"], file_id: str) -> FileResponse:
    """Отдать загруженный файл для preview или ручной проверки."""

    return FileResponse(resolve_stored_file(kind, file_id))


@router.post("/cad")
def upload_cad(file: UploadFile = File(...)) -> dict[str, Any]:
    """Сохранить пользовательскую STEP/STP/STL-модель без немедленного запуска."""

    return save_cad_upload(file)


@router.post("/image")
def upload_image(file: UploadFile = File(...)) -> dict[str, Any]:
    """Сохранить пользовательское фото без немедленного запуска."""

    return save_image_upload(file)
