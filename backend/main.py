from __future__ import annotations

from backend.app import create_app
from backend.routers import animation, health, storage


app = create_app(
    routers=[
        health.router,
        storage.router,
        animation.router,
    ],
)
