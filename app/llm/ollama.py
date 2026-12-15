from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..config_loader import load_config
from .usage import record_ollama_usage

logger = logging.getLogger("genta.ollama")

_session: requests.Session | None = None


def _get_session(max_retries: int, backoff: float) -> requests.Session:
    global _session
    if _session is None:
        _session = requests.Session()
        retry_strategy = Retry(
            total=max_retries,
            backoff_factor=backoff,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["POST", "GET"],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=10, pool_maxsize=20)
        _session.mount("http://", adapter)
        _session.mount("https://", adapter)
    return _session


def _ollama_cfg(timeout: int | None = None) -> tuple[str, str, int, int]:
    cfg = load_config().get("ollama") or {}
    url = str(cfg.get("url") or "http://127.0.0.1:11434").rstrip("/")
    model = str(cfg.get("model") or "gemma4:31b")
    timeout_s = int(timeout if timeout is not None else (cfg.get("timeout_s") or 300))
    max_retries = int(cfg.get("max_retries") or 2)
    return url, model, timeout_s, max_retries


def chat_messages(
    messages: list[dict[str, str]],
    *,
    timeout: int | None = None,
    think: bool | None = False,
) -> str:
    url, model, timeout_s, max_retries = _ollama_cfg(timeout)
    endpoint = f"{url}/api/chat"

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    if think is not None:
        payload["think"] = think

    session = _get_session(max_retries, 2)
    last_exception: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(
                "ollama chat model=%s messages=%s attempt=%s/%s",
                model,
                len(messages),
                attempt,
                max_retries,
            )
            resp = session.post(endpoint, json=payload, timeout=timeout_s)
            resp.raise_for_status()
            data = resp.json()
            record_ollama_usage(data if isinstance(data, dict) else None)
            message = data.get("message") or {}
            if isinstance(message, dict):
                content = (message.get("content") or "").strip()
                if content:
                    return content
            raise RuntimeError(f"Unexpected Ollama response: {data}")
        except Exception as exc:
            last_exception = exc
            logger.warning("ollama error attempt %s/%s: %s", attempt, max_retries, exc)
            if attempt < max_retries:
                time.sleep(2 ** (attempt - 1))

    if last_exception:
        raise last_exception
    raise RuntimeError("Ollama chat failed")


def chat_messages_stream(
    messages: list[dict[str, str]],
    *,
    timeout: int | None = None,
    think: bool | None = False,
) -> Iterator[str]:
    """Yield text chunks from Ollama /api/chat with stream=true."""
    url, model, timeout_s, max_retries = _ollama_cfg(timeout)
    endpoint = f"{url}/api/chat"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
    }
    if think is not None:
        payload["think"] = think

    session = _get_session(max_retries, 2)
    last_exception: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(
                "ollama stream model=%s messages=%s attempt=%s/%s",
                model,
                len(messages),
                attempt,
                max_retries,
            )
            with session.post(endpoint, json=payload, timeout=timeout_s, stream=True) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    record_ollama_usage(data if isinstance(data, dict) else None)
                    message = data.get("message") or {}
                    if isinstance(message, dict):
                        piece = message.get("content") or ""
                        if piece:
                            yield piece
                    if data.get("done"):
                        return
            return
        except Exception as exc:
            last_exception = exc
            logger.warning("ollama stream error attempt %s/%s: %s", attempt, max_retries, exc)
            if attempt < max_retries:
                time.sleep(2 ** (attempt - 1))

    if last_exception:
        raise last_exception
    raise RuntimeError("Ollama stream failed")
