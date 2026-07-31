from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from backend.services.health_service import health_status


router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health() -> dict[str, Any]:
    """Вернуть состояние backend и доступность PyBullet."""

    return health_status()
