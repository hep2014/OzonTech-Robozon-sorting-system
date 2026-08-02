from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from system.scripts.product_pipeline import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_product_config


CONFIG_PATH = Path(os.environ.get("SORTING_CONFIG_PATH", DEFAULT_CONFIG_PATH))
if not CONFIG_PATH.is_absolute():
    CONFIG_PATH = (PROJECT_ROOT / CONFIG_PATH).resolve()
CONFIG = load_product_config(CONFIG_PATH)


def current_config() -> dict[str, Any]:
    """Перечитать продуктовый конфиг, чтобы изменения применялись без рестарта backend."""

    global CONFIG
    CONFIG = load_product_config(CONFIG_PATH)
    return CONFIG


def animation_config() -> dict[str, Any]:
    """Вернуть конфиг, подготовленный именно для пользовательской GUI-анимации."""

    config = current_config()
    simulation = dict(config.get("simulation", {}))
    simulation["mode"] = "gui"
    simulation["realtime"] = True
    config = dict(config)
    config["simulation"] = simulation
    return config


def project_path(value: str | Path) -> Path:
    """Разрешить путь относительно корня проекта."""

    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()
