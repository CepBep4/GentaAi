from __future__ import annotations

import logging
import threading
import time
from typing import Any

_local = threading.local()
_ctx_lock = threading.Lock()
_ctx_cache: dict[str, float | int] = {"limit": 0, "at": 0.0}
logger = logging.getLogger("genta.usage")


class UsageAccumulator:
    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self.context_tokens = 0
        self.context_limit = 0

    def add(self, input_tokens: int = 0, output_tokens: int = 0) -> None:
        self.input_tokens += max(0, int(input_tokens or 0))
        self.output_tokens += max(0, int(output_tokens or 0))

    def note_prompt(self, prompt_tokens: int, context_limit: int = 0) -> None:
        """Размер последнего промпта — насколько занято окно контекста."""
        self.context_tokens = max(0, int(prompt_tokens or 0))
        if context_limit > 0:
            self.context_limit = int(context_limit)

    def to_dict(self) -> dict[str, int]:
        payload = {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "context_tokens": self.context_tokens,
        }
        if self.context_limit > 0:
            payload["context_limit"] = self.context_limit
        return payload


def get_usage_accumulator() -> UsageAccumulator | None:
    return getattr(_local, "acc", None)


def attach_usage_accumulator() -> UsageAccumulator:
    """Счётчик на потоке запроса. ContextVar сбрасывается между yield SSE."""
    acc = UsageAccumulator()
    _local.acc = acc
    return acc


def detach_usage_accumulator() -> None:
    _local.acc = None


def lookup_context_limit() -> int:
    """Фактическое окно загруженной модели (Ollama /api/ps), иначе из карточки модели."""
    now = time.time()
    with _ctx_lock:
        cached = int(_ctx_cache["limit"] or 0)
        if cached and now - float(_ctx_cache["at"] or 0) < 30:
            return cached
    limit = 0
    try:
        from ..config_loader import load_config
        import requests

        cfg = load_config().get("ollama") or {}
        url = str(cfg.get("url") or "http://127.0.0.1:11434").rstrip("/")
        model = str(cfg.get("model") or "")
        ps = requests.get(f"{url}/api/ps", timeout=5)
        ps.raise_for_status()
        loaded = ps.json().get("models") or []
        for item in loaded:
            name = str(item.get("model") or item.get("name") or "")
            if model and model not in name and name not in model:
                continue
            limit = int(item.get("context_length") or 0)
            if limit:
                break
        if not limit and model:
            show = requests.post(f"{url}/api/show", json={"model": model}, timeout=8)
            show.raise_for_status()
            info = show.json().get("model_info") or {}
            for key, value in info.items():
                if str(key).endswith("context_length"):
                    limit = int(value or 0)
                    break
    except Exception as exc:
        logger.debug("context limit lookup failed: %s", exc)
    if limit > 0:
        with _ctx_lock:
            _ctx_cache["limit"] = limit
            _ctx_cache["at"] = now
    return limit


def record_ollama_usage(data: dict[str, Any] | None) -> None:
    if not data or not isinstance(data, dict):
        return
    # В стриме итог только в последнем чанке; промежуточные не суммируем повторно.
    if data.get("done") is False:
        return
    acc = get_usage_accumulator()
    if not acc:
        return
    inp = data.get("prompt_eval_count")
    if inp is None:
        inp = data.get("prompt_tokens")
    out = data.get("eval_count")
    if out is None:
        out = data.get("completion_tokens")
    if inp is None and out is None:
        return
    cached = data.get("prompt_eval_cached_count")
    prompt_total = int(inp or 0) + max(0, int(cached or 0))
    acc.add(int(inp or 0), int(out or 0))
    acc.note_prompt(prompt_total, lookup_context_limit())
