from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class StoredFileRequest(BaseModel):
    """Запрос на запуск анимации по файлу из пользовательского хранилища."""

    file_id: str = Field(..., min_length=1)
    object_id: str | None = None


class ManualAnimationRequest(BaseModel):
    """Запрос на демонстрационный запуск маршрута без входного файла."""

    target_zone: Literal["B", "C", "D"]
