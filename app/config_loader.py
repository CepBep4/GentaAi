from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any


def _default_path() -> Path:
    env = os.getenv("GENTA_CONFIG_PATH", "").strip()
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[1] / "config" / "settings.json"


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    path = _default_path()
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise RuntimeError(f"Invalid genta config at {path}")
    return data


def reload_config() -> dict[str, Any]:
    load_config.cache_clear()
    return load_config()
