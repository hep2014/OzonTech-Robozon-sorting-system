from __future__ import annotations

import importlib.util
from typing import Any

from .config_service import current_config


def health_status() -> dict[str, Any]:
    """Собрать публичный статус backend и доступности PyBullet."""

    config = current_config()
    return {
        "status": "ok",
        "service": config["app"]["name"],
        "version": config["app"]["version"],
        "pybullet": importlib.util.find_spec("pybullet") is not None,
        "mode": config["simulation"]["mode"],
    }
