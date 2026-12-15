from __future__ import annotations

import logging

from fastapi import FastAPI

from .routes.assistant import router as assistant_router
from .routes.health import router as health_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="NAST3 Genta", version="0.1.0")
app.include_router(health_router)
app.include_router(assistant_router)
