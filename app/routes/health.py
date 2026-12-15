from __future__ import annotations

from fastapi import APIRouter

from ..config_loader import load_config
from ..db import ping

router = APIRouter(tags=["health"])


@router.get("/api/health")
def health() -> dict:
    cfg = load_config()
    db_ok = False
    db_error = None
    try:
        db_ok = ping()
    except Exception as exc:
        db_error = str(exc)
    return {
        "ok": db_ok,
        "service": cfg.get("name") or "genta",
        "db_ok": db_ok,
        "db_error": db_error,
        "ollama": cfg.get("ollama") or {},
    }
