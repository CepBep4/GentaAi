"""Сжатие ранней переписки в резюме, когда окно контекста заполняется."""

from __future__ import annotations

import logging
from typing import Any

from ..chats import store
from ..llm.ollama import chat_messages

logger = logging.getLogger("genta.context")

KEEP_RECENT = 4
FILL_THRESHOLD = 0.7
DEFAULT_LIMIT = 32768

_SUMMARY_SYSTEM = """
Ты сжимаешь переписку аналитического ассистента в рабочую память.
Сохрани: решения пользователя, периоды и фильтры, ключевые цифры, подтверждённые выводы.
Убери: сырой SQL, имена таблиц, повторы, черновые попытки, длинные таблицы,
внутренние указания «ищи дальше» и отказы проверки. Это не задача, которую ещё надо выполнить.
Не пиши, что поиск ведётся или продолжится: ход уже закончен.
Пиши по-русски, короткими пунктами. Если дано предыдущее резюме — влей новые факты, не теряй старые.
Верни только резюме, без преамбулы.
""".strip()


def _text(message: dict[str, Any]) -> str:
    return str(message.get("content") or message.get("text") or "").strip()


def _clip(text: str, limit: int = 4000) -> str:
    text = " ".join(text.split()) if len(text) < 500 else text.strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "…"


def estimate_tokens(*parts: str) -> int:
    total = sum(len(part or "") for part in parts)
    return max(1, total // 3)


def _usage_limit(chat: dict[str, Any] | None) -> tuple[int, int]:
    usage = (chat or {}).get("token_usage") or {}
    if not isinstance(usage, dict):
        usage = {}
    limit = int(usage.get("context_limit") or 0) or DEFAULT_LIMIT
    used = int(usage.get("context_tokens") or 0)
    return used, limit


def compacted_count(chat: dict[str, Any] | None, history_len: int) -> int:
    count = int((chat or {}).get("context_compacted_count") or 0)
    if count < 0 or count > history_len:
        return 0
    return count


def pending_slice(history: list[dict[str, Any]], already: int) -> list[dict[str, Any]]:
    end = max(already, len(history) - KEEP_RECENT)
    if end <= already:
        return []
    return list(history[already:end])


def should_compact(chat: dict[str, Any] | None, history: list[dict[str, Any]]) -> bool:
    already = compacted_count(chat, len(history))
    pending = pending_slice(history, already)
    if len(pending) < 2:
        return False
    used, limit = _usage_limit(chat)
    if used / limit >= FILL_THRESHOLD:
        return True
    visible = history[already:]
    summary = str((chat or {}).get("context_summary") or "")
    est = estimate_tokens(summary, "\n".join(_text(item) for item in visible))
    return est >= int(limit * FILL_THRESHOLD)


def fill_ratio(chat: dict[str, Any] | None) -> float | None:
    used, limit = _usage_limit(chat)
    if used <= 0 or limit <= 0:
        return None
    return used / limit


def summarize_dialog(previous: str, messages: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    buf: list[str] = []
    size = 0
    for message in messages:
        text = _clip(_text(message))
        if not text:
            continue
        role = str(message.get("role") or "user")
        piece = f"{role}: {text}"
        if size + len(piece) > 14000 and buf:
            chunks.append("\n\n".join(buf))
            buf = [piece]
            size = len(piece)
        else:
            buf.append(piece)
            size += len(piece)
    if buf:
        chunks.append("\n\n".join(buf))
    if not chunks:
        return previous.strip()

    summary = previous.strip()
    for chunk in chunks:
        prior = summary or "(пока нет)"
        raw = chat_messages(
            [
                {"role": "system", "content": _SUMMARY_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"Предыдущее резюме:\n{prior}\n\n"
                        f"Новый фрагмент диалога:\n{chunk}"
                    ),
                },
            ],
            think=False,
        )
        summary = str(raw or "").strip() or summary
    return summary[:12000]


def compact_history(
    chat_id: str | None,
    history: list[dict[str, Any]],
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Свернуть старые сообщения истории. В UI они остаются, в модель уходит резюме."""
    chat = store.get(chat_id) if chat_id else None
    history = list(history or [])
    already = compacted_count(chat, len(history))
    summary = str((chat or {}).get("context_summary") or "")
    pending = pending_slice(history, already)
    if not pending or (not force and not should_compact(chat, history)):
        recent = history[already:]
        return {
            "changed": False,
            "summary": summary,
            "recent": recent,
            "compacted_count": already,
            "detail": "Сжимать рано: ранних сообщений мало или окно ещё не заполнено.",
        }
    try:
        summary = summarize_dialog(summary, pending)
    except Exception:
        logger.exception("context compact failed")
        return {
            "changed": False,
            "summary": str((chat or {}).get("context_summary") or ""),
            "recent": history[already:],
            "compacted_count": already,
            "detail": "Не удалось сжать контекст, продолжаю с полной историей.",
        }
    new_count = already + len(pending)
    if chat_id:
        store.set_context_summary(chat_id, summary, new_count)
    return {
        "changed": True,
        "summary": summary,
        "recent": history[new_count:],
        "compacted_count": new_count,
        "folded": len(pending),
        "detail": f"Сжато ранних сообщений: {len(pending)}. В чате они остаются, модель видит резюме.",
    }


def fold_live_tail(
    summary: str,
    tail: list[dict[str, str]],
    *,
    keep: int = 4,
) -> tuple[str, list[dict[str, str]], bool]:
    """Свернуть промежуточные tool-шаги текущего хода, оставить хвост."""
    if len(tail) <= keep + 2:
        return summary, tail, False
    folded = tail[:-keep]
    try:
        summary = summarize_dialog(summary, folded)
    except Exception:
        logger.exception("live tail compact failed")
        return summary, tail, False
    return summary, tail[-keep:], True


def model_prefix(
    *,
    system: str,
    summary: str,
    recent: list[dict[str, Any]],
    user_message: str,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": system}]
    text = str(summary or "").strip()
    if text:
        messages.append(
            {
                "role": "system",
                "content": (
                    "Сжатая память ранней переписки. Эти сообщения больше не передаются целиком, "
                    "но факты из резюме обязательны:\n"
                    + text
                ),
            }
        )
    for item in recent:
        role = str(item.get("role") or "user")
        if role not in {"user", "assistant", "system"}:
            role = "user"
        content = _text(item)
        if content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_message.strip()})
    return messages
