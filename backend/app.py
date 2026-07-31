from __future__ import annotations

from collections.abc import Sequence

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.services.config_service import current_config, project_path


def create_app(routers: Sequence[APIRouter]) -> FastAPI:
    """Собрать FastAPI-приложение из routers и общей инфраструктуры."""

    config = current_config()
    app = FastAPI(
        title=config["app"]["name"],
        version=config["app"]["version"],
        description=config["app"]["description"],
    )
    configure_cors(app)
    include_routers(app, routers)
    mount_frontend(app, config)
    return app


def configure_cors(app: FastAPI) -> None:
    """Разрешить локальному Vite dev server обращаться к API."""

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


def include_routers(app: FastAPI, routers: Sequence[APIRouter]) -> None:
    """Подключить публичные HTTP-ручки backend."""

    for router in routers:
        app.include_router(router)


def mount_frontend(app: FastAPI, config: dict) -> None:
    """Подключить собранную панель управления, если frontend уже собран."""

    frontend_dist = project_path(config["paths"]["frontend_dist"])
    if frontend_dist.exists():
        # После `npm --prefix frontend run build` backend может отдавать собранную панель тем же процессом.
        app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
