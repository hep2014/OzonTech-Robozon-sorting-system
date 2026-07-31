from __future__ import annotations

import importlib.util
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from system.geometry import SUPPORTED_EXTENSIONS
from system.product_pipeline import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    SUPPORTED_IMAGE_EXTENSIONS,
    load_product_config,
    run_image_pipeline,
    run_manual_simulation,
    run_model_pipeline,
)


CONFIG_PATH = DEFAULT_CONFIG_PATH
CONFIG = load_product_config(CONFIG_PATH)

app = FastAPI(
    title=CONFIG["app"]["name"],
    version=CONFIG["app"]["version"],
    description=CONFIG["app"]["description"],
)

# Vite dev server ходит в API с другого порта, поэтому CORS включен только для локальной разработки.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class StoredFileRequest(BaseModel):
    """Запрос на запуск анимации по файлу из пользовательского хранилища."""

    file_id: str = Field(..., min_length=1)
    object_id: str | None = None


class ManualAnimationRequest(BaseModel):
    """Запрос на демонстрационный запуск маршрута без входного файла."""

    target_zone: Literal["B", "C", "D"]


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Вернуть состояние backend и доступность PyBullet."""

    config = _current_config()
    return {
        "status": "ok",
        "service": config["app"]["name"],
        "version": config["app"]["version"],
        "pybullet": importlib.util.find_spec("pybullet") is not None,
        "mode": config["simulation"]["mode"],
    }


@app.get("/api/storage")
def storage() -> dict[str, Any]:
    """Показать файлы, которые пользователь уже загрузил в продукт."""

    config = _current_config()
    uploads_dir = _uploads_root(config)
    return {
        "cad": _list_uploads(uploads_dir / "cad", "cad", SUPPORTED_EXTENSIONS),
        "images": _list_uploads(uploads_dir / "images", "images", SUPPORTED_IMAGE_EXTENSIONS),
    }


@app.get("/api/storage/{kind}/{file_id}")
def storage_file(kind: Literal["cad", "images"], file_id: str) -> FileResponse:
    """Отдать загруженный файл для preview или ручной проверки."""

    path = _resolve_stored_file(kind, file_id, _current_config())
    return FileResponse(path)


@app.post("/api/storage/cad")
def upload_cad(file: UploadFile = File(...)) -> dict[str, Any]:
    """Сохранить пользовательскую STEP/STP/STL-модель без немедленного запуска."""

    config = _current_config()
    target = _store_upload(
        file=file,
        original_name=Path(file.filename or "model").name,
        uploads_dir=_uploads_root(config) / "cad",
        allowed_extensions=SUPPORTED_EXTENSIONS,
        kind="CAD-модели",
    )
    return _stored_file_info(target, "cad")


@app.post("/api/storage/image")
def upload_image(file: UploadFile = File(...)) -> dict[str, Any]:
    """Сохранить пользовательское фото без немедленного запуска."""

    config = _current_config()
    target = _store_upload(
        file=file,
        original_name=Path(file.filename or "image").name,
        uploads_dir=_uploads_root(config) / "images",
        allowed_extensions=SUPPORTED_IMAGE_EXTENSIONS,
        kind="изображения",
    )
    return _stored_file_info(target, "images")


@app.post("/api/animation/cad")
def animate_cad(request: StoredFileRequest) -> dict[str, Any]:
    """Запустить PyBullet GUI-анимацию по загруженной CAD-модели."""

    config = _animation_config()
    path = _resolve_stored_file("cad", request.file_id, config)
    try:
        return run_model_pipeline(path, config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/animation/image")
def animate_image(request: StoredFileRequest) -> dict[str, Any]:
    """Запустить PyBullet GUI-анимацию по загруженному фото."""

    config = _animation_config()
    path = _resolve_stored_file("images", request.file_id, config)
    try:
        return run_image_pipeline(path, object_id=request.object_id or None, product_config=config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/animation/manual")
def animate_manual(request: ManualAnimationRequest) -> dict[str, Any]:
    """Запустить быстрый демонстрационный маршрут B/C/D без загрузки файла."""

    zone = request.target_zone
    payload = {
        "object_id": f"manual_zone_{zone.lower()}",
        "class_id": zone,
        "target_zone": zone,
        "command": f"route_to_zone_{zone.lower()}",
        "status": "ok",
        "bbox": None,
        "confidence": 1.0,
        "dimensions_mm": [300.0, 200.0, 200.0] if zone != "D" else [220.0, 220.0, 260.0],
    }
    return run_manual_simulation(payload, _animation_config())


def _current_config() -> dict[str, Any]:
    """Перечитать конфиг с диска, чтобы изменения применялись без рестарта."""

    global CONFIG
    CONFIG = load_product_config(CONFIG_PATH)
    return CONFIG


def _animation_config() -> dict[str, Any]:
    """Подготовить конфиг продукта для пользовательской GUI-анимации."""

    config = _current_config()
    simulation = dict(config.get("simulation", {}))
    simulation["mode"] = "gui"
    simulation["realtime"] = True
    config = dict(config)
    config["simulation"] = simulation
    return config


def _uploads_root(config: dict[str, Any]) -> Path:
    """Получить корень пользовательского хранилища загрузок."""

    return _project_path(config["paths"]["uploads_dir"])


def _list_uploads(upload_dir: Path, kind: str, allowed_extensions: set[str]) -> list[dict[str, Any]]:
    """Собрать компактные карточки файлов из пользовательского хранилища."""

    upload_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for path in sorted((item for item in upload_dir.iterdir() if item.is_file()), key=lambda item: item.stat().st_mtime, reverse=True):
        if path.suffix.lower() not in allowed_extensions:
            continue
        files.append(_stored_file_info(path, kind))
    return files


def _store_upload(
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
    target = uploads_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{_safe_filename(original_name)}"
    with target.open("wb") as stream:
        shutil.copyfileobj(file.file, stream)
    return target


def _resolve_stored_file(kind: Literal["cad", "images"], file_id: str, config: dict[str, Any]) -> Path:
    """Безопасно найти файл внутри backend/storage/uploads, не позволяя выйти из этой папки."""

    safe_name = Path(file_id).name
    if safe_name != file_id:
        raise HTTPException(status_code=404, detail="Файл не найден")

    root = _uploads_root(config) / kind
    path = (root / safe_name).resolve()
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="Файл не найден")
    return path


def _stored_file_info(path: Path, kind: str) -> dict[str, Any]:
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


def _project_path(value: str | Path) -> Path:
    """Разрешить путь относительно корня проекта."""

    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _safe_filename(value: str) -> str:
    """Очистить имя загруженного файла от символов, опасных для Windows-пути."""

    allowed = []
    for character in value:
        if character.isalnum() or character in {" ", "-", "_", ".", "х", "Х"}:
            allowed.append(character)
        else:
            allowed.append("_")
    return "".join(allowed).strip(" .") or "upload.bin"


frontend_dist = _project_path(CONFIG["paths"]["frontend_dist"])
if frontend_dist.exists():
    # После `npm --prefix frontend run build` backend может отдавать собранную панель тем же процессом.
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
