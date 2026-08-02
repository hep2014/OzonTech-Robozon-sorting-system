from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import HTTPException, UploadFile

from system.scripts.geometry import SUPPORTED_EXTENSIONS
from system.scripts.product_pipeline import SUPPORTED_IMAGE_EXTENSIONS

from .config_service import current_config, project_path


FileKind = Literal["cad", "images"]


def storage_snapshot(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Показать файлы, которые пользователь уже загрузил в продукт."""

    active_config = config or current_config()
    uploads_dir = uploads_root(active_config)
    return {
        "cad": list_uploads(uploads_dir / "cad", "cad", SUPPORTED_EXTENSIONS),
        "images": list_uploads(uploads_dir / "images", "images", SUPPORTED_IMAGE_EXTENSIONS),
    }


def save_cad_upload(file: UploadFile, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Сохранить пользовательскую STEP/STP/STL-модель и вернуть карточку файла."""

    target = store_upload(
        file=file,
        original_name=Path(file.filename or "model").name,
        uploads_dir=uploads_root(config or current_config()) / "cad",
        allowed_extensions=SUPPORTED_EXTENSIONS,
        kind="CAD-модели",
    )
    return stored_file_info(target, "cad")


def save_image_upload(file: UploadFile, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Сохранить пользовательское фото и вернуть карточку файла."""

    target = store_upload(
        file=file,
        original_name=Path(file.filename or "image").name,
        uploads_dir=uploads_root(config or current_config()) / "images",
        allowed_extensions=SUPPORTED_IMAGE_EXTENSIONS,
        kind="изображения",
    )
    return stored_file_info(target, "images")


def resolve_stored_file(kind: FileKind, file_id: str, config: dict[str, Any] | None = None) -> Path:
    """Безопасно найти файл внутри backend/storage/uploads, не позволяя выйти из этой папки."""

    safe_name = Path(file_id).name
    if safe_name != file_id:
        raise HTTPException(status_code=404, detail="Файл не найден")

    root = uploads_root(config or current_config()) / kind
    path = (root / safe_name).resolve()
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="Файл не найден")
    return path


def uploads_root(config: dict[str, Any]) -> Path:
    """Получить корень пользовательского хранилища загрузок."""

    return project_path(config["paths"]["uploads_dir"])


def list_uploads(upload_dir: Path, kind: str, allowed_extensions: set[str]) -> list[dict[str, Any]]:
    """Собрать компактные карточки файлов из пользовательского хранилища."""

    upload_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for path in sorted((item for item in upload_dir.iterdir() if item.is_file()), key=lambda item: item.stat().st_mtime, reverse=True):
        if path.suffix.lower() not in allowed_extensions:
            continue
        files.append(stored_file_info(path, kind))
    return files


def store_upload(
    *,
    file: UploadFile,
    original_name: str,
    uploads_dir: Path,
    allowed_extensions: set[str],
    kind: str,
) -> Path:
    """Сохранить загруженный файл в пользовательское хранилище."""

    suffix = Path(original_name).suffix.lower()
    if suffix not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Неподдерживаемый формат {kind}: {suffix}")

    uploads_dir.mkdir(parents=True, exist_ok=True)
    target = uploads_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{safe_filename(original_name)}"
    with target.open("wb") as stream:
        shutil.copyfileobj(file.file, stream)
    return target


def stored_file_info(path: Path, kind: str) -> dict[str, Any]:
    """Сформировать JSON-карточку загруженного файла."""

    stat = path.stat()
    return {
        "id": path.name,
        "name": path.name,
        "kind": kind,
        "size_bytes": stat.st_size,
        "created_at": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
        "preview_url": f"/api/storage/{kind}/{path.name}",
    }


def safe_filename(value: str) -> str:
    """Очистить имя загруженного файла от символов, опасных для Windows-пути."""

    allowed = []
    for character in value:
        if character.isalnum() or character in {" ", "-", "_", ".", "х", "Х"}:
            allowed.append(character)
        else:
            allowed.append("_")
    return "".join(allowed).strip(" .") or "upload.bin"
