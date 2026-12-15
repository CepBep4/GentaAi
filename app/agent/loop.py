from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Iterator
from typing import Any

from ..config_loader import load_config
from ..llm.ollama import chat_messages, chat_messages_stream
from ..llm.usage import attach_usage_accumulator, detach_usage_accumulator, get_usage_accumulator
from ..chats import store as chat_store
from ..tools.notes import bind_note_chat
from ..tools.registry import run_tool
from ..tools.sql import dumps_tool_result, observe_sql
from .context_compact import (
    DEFAULT_LIMIT,
    compact_history,
    estimate_tokens,
    fill_ratio,
    fold_live_tail,
    model_prefix,
    should_compact,
    summarize_dialog,
)
from .parse import parse_agent_action
from .prompts import agent_datetime_context, build_system_message
from .researcher import iter_researcher
from .supervisor import iter_supervisor

logger = logging.getLogger("genta.agent")


def _usage_fields() -> dict[str, Any]:
    acc = get_usage_accumulator()
    if not acc:
        return {}
    return {"usage": acc.to_dict()}

TOOL_LABELS = {
    "domain_glossary": "Уточняю термины",
    "analyze_dialogs": "Смотрю, как разбирать диалоги",
    "list_tables": "Смотрю, какие данные есть",
    "describe_table": "Разбираюсь в данных",
    "run_sql": "Ищу нужные данные",
    "share_dialog": "Готовлю диалог к прослушиванию",
    "share_chart": "Готовлю график",
    "share_dashboard": "Собираю дашборд",
    "compress_context": "Сжимаю контекст",
    "list_notes": "Читаю заметки",
    "save_note": "Сохраняю заметку",
    "delete_note": "Удаляю заметку",
}

STATUS_LABELS = {
    "thinking": "Думаю",
    "planning": "Планирую действия",
    "analyzing": "Разбираю результат",
    "answering": "Пишу ответ",
    "validating": "Проверяю ответ",
    "researching": "Расширяю исследование",
    "ask_user": "Уточняю детали",
    "tool": "Ищу нужные данные",
}

_TABLE_LABELS = {
    "calls": "звонки",
    "mvr_call_metrics": "звонки",
    "operators": "операторы",
    "campaigns": "кампании",
    "dialogs": "диалоги",
}

_TECHNICAL_RE = re.compile(
    r"(?i)"
    r"\b("
    r"select|with|from|join|where|group by|order by|insert|update|delete|sql|"
    r"query|schema|table|column|index|metadata|json|postgres|database|db|"
    r"null|true|false|count|avg|sum|limit|offset|cte|uuid"
    r")\b"
    r"|[{}`]|::|[a-z]+_[a-z0-9_]+|[A-Z]{2,}[a-z]+|[a-z]+[A-Z][a-zA-Z]+"
)

_ANSWER_PROMPT = (
    "Теперь напиши финальный ответ пользователю безопасным HTML "
    "(h3/p/ul/li/table/thead/tbody/tr/th/td + assistant-hl / assistant-callout / assistant-kpi).\n"
    "Не используй markdown-заголовки ### и markdown-таблицы | ... |.\n"
    "Без JSON, без обёрток, без поля final.\n"
    "Опирайся только на уже полученные факты.\n"
    "Ход работы уже закончен. Это готовый ответ, не статус процесса.\n"
    "Не пиши, что поиск ведётся, идёт или продолжится.\n"
    "Если конкретного звонка или цифры в фактах нет — прямо скажи, что определить не удалось, "
    "и приведи только то, что уже подтверждено.\n"
    "Язык — простой и деловой, для человека без IT.\n"
    "Запрещено: SQL, имена таблиц/колонок, metadata, snake_case, JSON, tools,\n"
    "каналы L/R, denoise/gain и прочие технические детали.\n"
    "Технические термины в ответе не нужны.\n"
    "Маркеры [[dialog:...]], [[chart:...]] и [[dashboard:...]] оставляй отдельными строками "
    "без пояснений — ровно там, где они нужны по смыслу (можно в середине ответа)."
)

_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```", re.M)
_INLINE_TECH_RE = re.compile(
    r"`[^`]+`"
    r"|\b(?:SELECT|WITH|FROM|JOIN|WHERE|GROUP BY|ORDER BY|INSERT|UPDATE|DELETE)\b"
    r"|\b(?:mvr_call_metrics|analytics_reports|analytics_report_blocks|analytics_report_sheets)\b"
    r"|\b(?:payment_amount|payment_date|status_raw|has_debt_metadata|intent_payment|nedozvon)\b"
    r"|\b(?:metadata|snake_case|camelCase|Postgres|PostgreSQL|JSONB?)\b"
    r"|\b(?:run_sql|list_tables|describe_table|domain_glossary|share_dialog|share_chart|share_dashboard)\b"
    r"|\b(?:track_id)\b",
    re.I,
)


def _history_to_messages(history: list[dict[str, str]]) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for item in history:
        role = str(item.get("role") or "").strip().lower()
        text = str(item.get("content") or item.get("text") or "").strip()
        if not text:
            continue
        if role not in {"user", "assistant", "system"}:
            role = "user"
        messages.append({"role": role, "content": text})
    return messages


def _sanitize_status(text: str | None) -> str:
    value = " ".join(str(text or "").split()).strip(" .")
    if not value:
        return ""
    if _TECHNICAL_RE.search(value):
        return ""
    return value


def _human_table(name: str) -> str:
    key = str(name or "").strip()
    if not key:
        return "данных"
    return _TABLE_LABELS.get(key, key.replace("_", " "))


_HTML_BLOCK_PARK_RE = re.compile(
    r"<(div|section|article|span|mark|p|ul|ol|table|blockquote|h[1-4])\b[^>]*>[\s\S]*?</\1>",
    re.I,
)
_HTML_INLINE_PARK_RE = re.compile(
    r"</?(?:strong|em|b|i|u|br|li|td|th|thead|tbody|tr)(?:\s[^>]*)?/?>",
    re.I,
)


def _park_html_blocks(text: str, park) -> str:
    """Парковать HTML блоками (с вложенностью одного уровня через повторные проходы)."""
    prev = None
    current = text
    # Несколько проходов, чтобы вложенные div/span тоже уезжали целиком.
    for _ in range(8):
        if current == prev:
            break
        prev = current
        current = _HTML_BLOCK_PARK_RE.sub(park, current)
    current = _HTML_INLINE_PARK_RE.sub(park, current)
    return current


_PARK_TOKEN_RE = re.compile(r"%%NASTPK_(\d+)%%")
_LEAKED_DIALOG_RE = re.compile(r"⟦DIALOG(\d+)⟧")


def _park_token(idx: int) -> str:
    return f"%%NASTPK_{idx}%%"


def _humanize_answer(answer: str) -> str:
    """Убрать из ответа пользователю явный техмусор (код, SQL, имена полей/tools)."""
    text = str(answer or "")
    # Сохраняем маркеры медиа и HTML-разметку акцентов, чтобы не задеть чисткой.
    markers: list[str] = []

    def _park(match: re.Match[str]) -> str:
        markers.append(match.group(0))
        return _park_token(len(markers) - 1)

    text = re.sub(r"\[\[(?:dialog|chart|dashboard):[^\]]+\]\]", _park, text)
    text = _park_html_blocks(text, _park)
    text = _CODE_FENCE_RE.sub("", text)
    # Убрать строки, где сплошной техжаргон.
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            cleaned_lines.append(line)
            continue
        # Строки-плейсхолдеры HTML/медиа не чистим.
        if "%%NASTPK_" in stripped or "⟦DIALOG" in stripped:
            cleaned_lines.append(line)
            continue
        tech_hits = len(_INLINE_TECH_RE.findall(stripped))
        if tech_hits >= 2 and len(stripped) < 220:
            continue
        line2 = _INLINE_TECH_RE.sub("", line)
        line2 = re.sub(r"[ \t]{2,}", " ", line2).rstrip()
        if line2.strip():
            cleaned_lines.append(line2)
    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    # С конца, чтобы PK_10 не задевал PK_1.
    for idx in range(len(markers) - 1, -1, -1):
        text = text.replace(_park_token(idx), markers[idx])
    return text


def _resolve_leaked_park_tokens(
    text: str,
    *,
    dialogs: list[dict[str, Any]] | None = None,
) -> str:
    """Подставить утекшие плейсхолдеры (модель иногда копирует ⟦DIALOG0⟧)."""
    value = str(text or "")
    dialog_ids = [
        str(item.get("track_id") or "").strip()
        for item in (dialogs or [])
        if str(item.get("track_id") or "").strip()
    ]
    already = set(re.findall(r"\[\[dialog:([^\]]+)\]\]", value))
    unused = [tid for tid in dialog_ids if tid not in already]

    def _repl_dialog(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        # 1) точный индекс, если ещё не использован в тексте
        if 0 <= idx < len(dialog_ids) and dialog_ids[idx] not in already:
            tid = dialog_ids[idx]
            already.add(tid)
            if tid in unused:
                unused.remove(tid)
            return f"[[dialog:{tid}]]"
        # 2) следующий неиспользованный диалог по порядку
        if unused:
            tid = unused.pop(0)
            already.add(tid)
            return f"[[dialog:{tid}]]"
        # 3) не удалять карточку — лучше повторить известный id, чем пропажа
        if 0 <= idx < len(dialog_ids):
            return f"[[dialog:{dialog_ids[idx]}]]"
        if dialog_ids:
            return f"[[dialog:{dialog_ids[-1]}]]"
        return match.group(0)

    value = _LEAKED_DIALOG_RE.sub(_repl_dialog, value)
    # Нерезолвленные park-токены HTML/медиа убрать только если пустые
    value = _PARK_TOKEN_RE.sub("", value)
    return value


def _dashboard_covers_chart(text: str, chart_id: str, dashboards: list[dict[str, Any]] | None) -> bool:
    cid = str(chart_id or "").strip()
    if not cid or not dashboards:
        return False
    for dash in dashboards:
        did = str(dash.get("dashboard_id") or "").strip()
        if not did:
            continue
        if f"[[dashboard:{did}]]" not in text:
            continue
        chart_ids = dash.get("chart_ids") or []
        if cid in {str(x) for x in chart_ids}:
            return True
        embedded = dash.get("charts") or []
        if any(str(c.get("chart_id") or "") == cid for c in embedded if isinstance(c, dict)):
            return True
    return False


def _ensure_media_markers(
    answer: str,
    *,
    dialogs: list[dict[str, Any]] | None = None,
    charts: list[dict[str, Any]] | None = None,
    dashboards: list[dict[str, Any]] | None = None,
) -> str:
    text = _resolve_leaked_park_tokens(
        _humanize_answer(answer or ""),
        dialogs=dialogs,
    )
    for item in dialogs or []:
        tid = str(item.get("track_id") or "").strip()
        if not tid:
            continue
        marker = f"[[dialog:{tid}]]"
        if marker not in text:
            text = f"{text}\n\n{marker}" if text else marker
    for item in dashboards or []:
        did = str(item.get("dashboard_id") or "").strip()
        if not did:
            continue
        marker = f"[[dashboard:{did}]]"
        if marker not in text:
            text = f"{text}\n\n{marker}" if text else marker
    for item in charts or []:
        cid = str(item.get("chart_id") or "").strip()
        if not cid:
            continue
        marker = f"[[chart:{cid}]]"
        if marker in text:
            continue
        if _dashboard_covers_chart(text, cid, dashboards):
            continue
        text = f"{text}\n\n{marker}" if text else marker
    return text


def _ensure_dialog_markers(answer: str, dialogs: list[dict[str, Any]]) -> str:
    # backward-compatible alias
    return _ensure_media_markers(answer, dialogs=dialogs)


def _fallback_tool_label(name: str, args: dict[str, Any]) -> str:
    if name == "share_dialog":
        return "Готовлю диалог к прослушиванию"
    if name == "share_chart":
        return "Готовлю график"
    if name == "share_dashboard":
        return "Собираю дашборд"
    if name == "describe_table":
        topic = _human_table(str(args.get("table") or ""))
        if topic and topic != "данных":
            return f"Разбираюсь, как устроены {topic}"
        return "Разбираюсь в данных"
    if name == "run_sql":
        query = str(args.get("query") or "")
        lowered = query.lower()
        if "conversion" in lowered or "конверс" in lowered:
            return "Изучаю конверсию"
        if "payment" in lowered or "сбор" in lowered or "оплат" in lowered:
            return "Ищу данные по сборам"
        if "отказ" in lowered or "reject" in lowered:
            return "Смотрю отказы"
        if "недозвон" in lowered or "no_answer" in lowered or "no-answer" in lowered:
            return "Смотрю недозвоны"
        tables = re.findall(r"(?i)\b(?:from|join)\s+([a-z_][a-z0-9_]*)", query)
        if tables:
            return f"Ищу данные по теме: {_human_table(tables[0])}"
        return "Ищу нужные данные"
    return TOOL_LABELS.get(name, "Ищу нужные данные")


def _tool_label(name: str, args: dict[str, Any], status: str | None = None) -> str:
    custom = _sanitize_status(status)
    if custom:
        return custom
    return _fallback_tool_label(name, args)


def _status_event(status: str, *, step: int | None = None, **extra: Any) -> dict[str, Any]:
    label = extra.pop("label", None)
    payload = {
        "type": "status",
        "status": status,
        "label": _sanitize_status(label) or STATUS_LABELS.get(status, status),
        "ts": int(time.time() * 1000),
        **extra,
    }
    if step is not None:
        payload["step"] = step
    return payload


def _chunk_text(text: str, size: int = 16) -> Iterator[str]:
    value = text or ""
    for idx in range(0, len(value), size):
        yield value[idx : idx + size]


def _stream_text_as_tokens(text: str) -> Iterator[dict[str, Any]]:
    """Отдать готовый текст по кускам без повторной генерации LLM."""
    yield _status_event("answering")
    yield {"type": "answer_start", "ts": int(time.time() * 1000)}
    accumulated = ""
    for piece in _chunk_text(text or "", size=24):
        accumulated += piece
        yield {"type": "token", "text": piece}
        time.sleep(0.008)
    answer = accumulated.strip() or (text or "").strip()
    if not answer:
        answer = "Не удалось сформировать ответ. Попробуйте переформулировать вопрос."
        yield {"type": "token", "text": answer}
    yield {"type": "answer", "text": answer}


def _context_is_full(messages: list[dict[str, str]]) -> bool:
    acc = get_usage_accumulator()
    if acc and acc.context_limit and acc.context_tokens:
        if acc.context_tokens / acc.context_limit >= 0.75:
            return True
    used = estimate_tokens("\n".join(str(item.get("content") or "") for item in messages))
    return used >= int(DEFAULT_LIMIT * 0.6)


_INTERNAL_FACT_MARKERS = (
    "Проверка не приняла ответ",
    "Ищи дальше по этой подсказке",
    "Лимит шагов исчерпан",
    "JSON вызова инструмента нельзя",
    "Исследовательский режим уже включён",
)


def _facts_for_answer(messages: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Лента хода без системного промпта, JSON с final и внутренних указаний проверки."""
    facts: list[dict[str, Any]] = []
    for item in messages:
        if str(item.get("role") or "") == "system":
            continue
        content = str(item.get("content") or "")
        if '"final"' in content:
            continue
        if any(marker in content for marker in _INTERNAL_FACT_MARKERS):
            continue
        if content.strip():
            facts.append(item)
    return facts


def _stream_final_answer(
    *,
    messages: list[dict[str, str]],
    user_message: str,
    draft: str,
    verified: bool = False,
) -> Iterator[dict[str, Any]]:
    # После жёсткой проверки контролёра ответ уже готов, второй раз модель его не пишет.
    if verified and (draft or "").strip():
        yield from _stream_text_as_tokens(draft.strip())
        return

    answer_prefix = f"{agent_datetime_context()}\n\n{_ANSWER_PROMPT}"
    stream_messages: list[dict[str, str]]
    if _context_is_full(messages):
        yield _status_event("thinking", label="Сжимаю контекст")
        facts = _facts_for_answer(messages)
        try:
            summary = summarize_dialog("", facts)
        except Exception:
            logger.exception("answer summary failed")
            summary = ""
        if summary.strip():
            logger.info("answer re-requested after summary chars=%s", len(summary))
            draft_text = (draft or "").strip()
            draft_block = ""
            if draft_text and not (draft_text.startswith("{") and '"tool"' in draft_text):
                draft_block = (
                    "\n\nУже собранный итог. Сохрани его смысл и не подменяй "
                    "сообщением, что поиск ещё идёт:\n"
                    + draft_text[:4000]
                )
            stream_messages = [
                {"role": "system", "content": answer_prefix},
                {
                    "role": "user",
                    "content": (
                        f"Вопрос:\n{user_message.strip()}\n\n"
                        "Факты из уже законченной проверки. Опирайся только на них "
                        "и напиши готовый ответ. Не пиши, что поиск ещё ведётся:\n"
                        f"{summary.strip()}"
                        f"{draft_block}"
                    ),
                },
            ]
        else:
            stream_messages = list(messages)
            stream_messages.append({"role": "user", "content": answer_prefix})
    else:
        stream_messages = list(messages)
        stream_messages.append({"role": "user", "content": answer_prefix})

    yield _status_event("answering")
    yield {"type": "answer_start", "ts": int(time.time() * 1000)}

    accumulated = ""
    try:
        for piece in chat_messages_stream(stream_messages, think=False):
            if not piece:
                continue
            accumulated += piece
            yield {"type": "token", "text": piece}
    except Exception as exc:
        logger.warning("final answer stream failed: %s", exc)
        if not accumulated:
            raise

    answer = accumulated.strip()
    if not answer:
        answer = "Не удалось сформировать ответ. Попробуйте переформулировать вопрос."
        yield {"type": "token", "text": answer}
    yield {"type": "answer", "text": answer}
    return answer


def _append_dialog(shared_dialogs: list[dict[str, Any]], result: dict[str, Any]) -> dict[str, Any] | None:
    dialog_payload = {
        "track_id": result.get("track_id"),
        "operator": result.get("operator"),
        "creditor": result.get("creditor"),
        "created_at": result.get("created_at"),
        "status_raw": result.get("status_raw"),
    }
    tid = dialog_payload.get("track_id")
    if not tid:
        return None
    if any(d.get("track_id") == tid for d in shared_dialogs):
        return dialog_payload
    shared_dialogs.append(dialog_payload)
    return dialog_payload


def _append_chart(shared_charts: list[dict[str, Any]], result: dict[str, Any]) -> dict[str, Any] | None:
    chart = result.get("chart") if isinstance(result.get("chart"), dict) else None
    if not chart:
        return None
    cid = str(chart.get("chart_id") or result.get("chart_id") or "").strip()
    if not cid:
        return None
    payload = {**chart, "chart_id": cid}
    if any(c.get("chart_id") == cid for c in shared_charts):
        return payload
    shared_charts.append(payload)
    return payload


def _append_dashboard(
    shared_dashboards: list[dict[str, Any]],
    shared_charts: list[dict[str, Any]],
    result: dict[str, Any],
) -> dict[str, Any] | None:
    dashboard = result.get("dashboard") if isinstance(result.get("dashboard"), dict) else None
    if not dashboard:
        return None
    did = str(dashboard.get("dashboard_id") or result.get("dashboard_id") or "").strip()
    if not did:
        return None
    charts = dashboard.get("charts") if isinstance(dashboard.get("charts"), list) else []
    if not charts and isinstance(result.get("charts"), list):
        charts = result["charts"]
    for chart in charts:
        if isinstance(chart, dict):
            _append_chart(shared_charts, {"chart": chart, "chart_id": chart.get("chart_id")})
    payload = {
        **dashboard,
        "dashboard_id": did,
        "chart_ids": dashboard.get("chart_ids")
        or [str(c.get("chart_id")) for c in charts if isinstance(c, dict) and c.get("chart_id")],
        "charts": charts,
    }
    if any(d.get("dashboard_id") == did for d in shared_dashboards):
        return payload
    shared_dashboards.append(payload)
    return payload


def iter_agent(
    *,
    user_message: str,
    history: list[dict[str, str]] | None = None,
    advanced: bool = False,
    declined_advanced: bool = False,
    research: bool = False,
    declined_research: bool = False,
    chat_id: str | None = None,
) -> Iterator[dict[str, Any]]:
    cfg = load_config()
    max_steps = int((cfg.get("agent") or {}).get("max_steps") or 10)
    advanced_mode = bool(advanced)
    research_mode = bool(research)
    bind_note_chat(chat_id)
    chat_notes = chat_store.notes(chat_id) if chat_id else []
    history_messages = _history_to_messages(history or [])
    chat = chat_store.get(chat_id) if chat_id else None
    ratio = fill_ratio(chat)
    if ratio is not None and ratio >= 0.7:
        context_hint = (
            f"Контекст заполнен примерно на {round(ratio * 100)}%. "
            "До тяжёлых шагов вызови compress_context: ранняя переписка свернётся в резюме."
        )
    elif ratio is not None and ratio >= 0.5:
        context_hint = (
            f"Контекст заполнен примерно на {round(ratio * 100)}%. "
            "Если места перестанет хватать, вызови compress_context."
        )
    else:
        context_hint = (
            "Если окно контекста заполнится, вызови compress_context. "
            "Ранняя переписка свернётся в резюме, последние реплики останутся."
        )
    system_message = build_system_message(
        advanced=advanced_mode,
        declined_advanced=bool(declined_advanced) and not advanced_mode,
        research=research_mode,
        declined_research=bool(declined_research) and not research_mode,
        notes=chat_notes,
        context_hint=context_hint,
    )

    steps: list[dict[str, Any]] = []
    shared_dialogs: list[dict[str, Any]] = []
    shared_charts: list[dict[str, Any]] = []
    shared_dashboards: list[dict[str, Any]] = []
    draft_final = ""
    advanced_reviewed = False
    sql_state: dict[str, str] = {"block": "", "query": "", "note": ""}
    started_ms = int(time.time() * 1000)

    yield _status_event("thinking", step=1)

    attach_usage_accumulator()
    try:
        will_compact = bool(chat_id) and should_compact(chat, history_messages)
        if will_compact:
            yield _status_event("thinking", step=1, label="Сжимаю контекст")
        packed = (
            compact_history(chat_id, history_messages, force=False)
            if chat_id
            else {
                "changed": False,
                "summary": "",
                "recent": history_messages,
                "compacted_count": 0,
            }
        )
        if packed.get("changed"):
            yield {
                "type": "context",
                "summary": packed.get("summary") or "",
                "compacted_count": packed.get("compacted_count") or 0,
                "label": "Сжимаю контекст",
                "ts": int(time.time() * 1000),
            }
        messages = model_prefix(
            system=system_message,
            summary=str(packed.get("summary") or ""),
            recent=list(packed.get("recent") or []),
            user_message=user_message,
        )
        prefix_len = len(messages)
        for step_idx in range(1, max_steps + 1):
            yield _status_event("thinking", step=step_idx)
            raw = chat_messages(messages)
            yield _status_event("planning", step=step_idx)
            action = parse_agent_action(raw)
            logger.info("agent step=%s action_keys=%s", step_idx, list(action.keys()))

            if action.get("error") == "empty_tool":
                messages.append({"role": "assistant", "content": raw or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Это не ответ пользователю. Либо вызови tool с именем, "
                            'либо верни {"final":"текст"}.'
                        ),
                    }
                )
                continue

            if action.get("error") == "empty_model_output":
                steps.append({"step": step_idx, "raw": raw, "error": "empty_model_output"})
                messages.append({"role": "assistant", "content": raw or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            'Верни JSON: {"status":"Кратко что делаю","tool":"...","args":{...}} '
                            'или {"final":"..."}'
                        ),
                    }
                )
                continue

            if action.get("ask_user"):
                question = str(action.get("question") or "").strip() or (
                    "Уточните, пожалуйста, что именно нужно проверить?"
                )
                options = action.get("options") if isinstance(action.get("options"), list) else []
                steps.append(
                    {
                        "step": step_idx,
                        "ask_user": True,
                        "question": question,
                        "options": options,
                        "raw": raw[:2000],
                    }
                )
                elapsed_ms = int(time.time() * 1000) - started_ms
                yield {
                    "type": "ask_user",
                    "question": question,
                    "options": options,
                    "label": "Уточняю детали",
                    "status": "ask_user",
                    "steps": steps,
                    "elapsed_ms": elapsed_ms,
                    "ts": int(time.time() * 1000),
                    **_usage_fields(),
                }
                yield {
                    "type": "done",
                    "ask_user": True,
                    "steps_count": len(steps),
                    "elapsed_ms": elapsed_ms,
                    **_usage_fields(),
                }
                return

            if action.get("ask_advanced") and not advanced_mode:
                question = str(action.get("question") or "").strip() or (
                    "Хотите получить ответ в продвинутом режиме с дополнительной проверкой?"
                )
                steps.append(
                    {
                        "step": step_idx,
                        "ask_advanced": True,
                        "question": question,
                        "raw": raw[:2000],
                    }
                )
                elapsed_ms = int(time.time() * 1000) - started_ms
                yield {
                    "type": "ask_advanced",
                    "question": question,
                    "label": "Уточняю формат ответа",
                    "status": "ask_advanced",
                    "steps": steps,
                    "elapsed_ms": elapsed_ms,
                    "ts": int(time.time() * 1000),
                    **_usage_fields(),
                }
                yield {
                    "type": "done",
                    "ask_advanced": True,
                    "steps_count": len(steps),
                    "elapsed_ms": elapsed_ms,
                    **_usage_fields(),
                }
                return

            if action.get("ask_advanced") and advanced_mode:
                messages.append({"role": "assistant", "content": raw or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Продвинутый режим уже включён. Не предлагай ask_advanced. "
                            'Продолжи исследование или верни {"final":"..."}.'
                        ),
                    }
                )
                continue

            if action.get("ask_research") and not research_mode:
                question = str(action.get("question") or "").strip() or (
                    "Хотите включить исследовательский режим для более полного разбора?"
                )
                steps.append(
                    {
                        "step": step_idx,
                        "ask_research": True,
                        "question": question,
                        "raw": raw[:2000],
                    }
                )
                elapsed_ms = int(time.time() * 1000) - started_ms
                yield {
                    "type": "ask_research",
                    "question": question,
                    "label": "Уточняю глубину разбора",
                    "status": "ask_research",
                    "steps": steps,
                    "elapsed_ms": elapsed_ms,
                    "ts": int(time.time() * 1000),
                    **_usage_fields(),
                }
                yield {
                    "type": "done",
                    "ask_research": True,
                    "steps_count": len(steps),
                    "elapsed_ms": elapsed_ms,
                    **_usage_fields(),
                }
                return

            if action.get("ask_research") and research_mode:
                messages.append({"role": "assistant", "content": raw or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Исследовательский режим уже включён. Не предлагай ask_research. "
                            'Продолжи исследование или верни {"final":"..."}.'
                        ),
                    }
                )
                continue

            if "final" in action:
                if sql_state.get("block") and step_idx < max_steps:
                    messages.append({"role": "assistant", "content": raw or ""})
                    messages.append(
                        {
                            "role": "user",
                            "content": sql_state.get("note")
                            or "Запрос к базе ещё не разобран. Исправь его и вызови run_sql снова.",
                        }
                    )
                    steps.append(
                        {
                            "step": step_idx,
                            "sql_retry": sql_state.get("block"),
                            "raw": (raw or "")[:2000],
                        }
                    )
                    yield _status_event(
                        "thinking",
                        step=step_idx,
                        label="Поправляю запрос к базе",
                    )
                    continue
                draft_final = str(action.get("final") or "").strip()
                if draft_final.startswith("{") and '"tool"' in draft_final:
                    messages.append({"role": "assistant", "content": raw or ""})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "JSON вызова инструмента нельзя отдавать пользователю. "
                                "Выполни tool, затем верни обычный текст в final."
                            ),
                        }
                    )
                    continue
                if advanced_mode and not research_mode and step_idx < max_steps:
                    accepted = False
                    hint = ""
                    yield _status_event("validating", step=step_idx, label="Проверяю, достаточно ли фактов")
                    for event in iter_supervisor(
                        user_message=user_message,
                        draft=draft_final,
                        steps=steps,
                        guide_search=True,
                    ):
                        if event.get("type") == "supervisor_done":
                            accepted = bool(event.get("accepted"))
                            hint = str(event.get("hint") or "").strip()
                            for item in event.get("steps") or []:
                                steps.append(item)
                            continue
                        if event.get("type") == "dialog" and isinstance(event.get("dialog"), dict):
                            _append_dialog(shared_dialogs, event["dialog"])
                        elif event.get("type") == "chart" and isinstance(event.get("chart"), dict):
                            _append_chart(shared_charts, event)
                        elif event.get("type") == "dashboard" and isinstance(event.get("dashboard"), dict):
                            _append_dashboard(shared_dashboards, shared_charts, event)
                        yield event
                    advanced_reviewed = True
                    if not accepted:
                        draft_final = ""
                        messages.append({"role": "assistant", "content": raw})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "Проверка не приняла ответ. Пользователю его не отдавай. "
                                    "Ищи дальше по этой подсказке и снова верни final обычным текстом:\n"
                                    + (hint or "Пересчитай ключевые цифры другим срезом.")
                                ),
                            }
                        )
                        steps.append(
                            {
                                "step": step_idx,
                                "review_rejected": True,
                                "hint": hint,
                                "raw": raw[:2000],
                            }
                        )
                        yield _status_event(
                            "thinking",
                            step=step_idx,
                            label="Ищу ещё по замечанию проверки",
                        )
                        continue
                steps.append({"step": step_idx, "final_draft": draft_final, "raw": raw})
                messages.append({"role": "assistant", "content": raw})
                break

            tool_name = str(action.get("tool") or "")
            tool_args = action.get("args") if isinstance(action.get("args"), dict) else {}
            label = _tool_label(tool_name, tool_args, action.get("status"))
            yield {
                "type": "tool_start",
                "status": "tool",
                "label": label,
                "tool": tool_name,
                "args": tool_args,
                "step": step_idx,
                "ts": int(time.time() * 1000),
            }
            if tool_name == "compress_context":
                packed = compact_history(chat_id, history_messages, force=True)
                summary = str(packed.get("summary") or "")
                tail = messages[prefix_len:]
                summary, tail, folded_tail = fold_live_tail(summary, tail)
                if folded_tail and chat_id:
                    chat_store.set_context_summary(
                        chat_id,
                        summary,
                        int(packed.get("compacted_count") or 0),
                    )
                prefix = model_prefix(
                    system=system_message,
                    summary=summary,
                    recent=list(packed.get("recent") or []),
                    user_message=user_message,
                )
                messages[:] = prefix + tail
                prefix_len = len(prefix)
                result = {
                    "ok": True,
                    "detail": packed.get("detail") or "Контекст сжат",
                    "folded": int(packed.get("folded") or 0),
                    "live_tail_folded": folded_tail,
                }
                if packed.get("changed") or folded_tail:
                    yield {
                        "type": "context",
                        "summary": summary,
                        "compacted_count": packed.get("compacted_count") or 0,
                        "label": "Сжимаю контекст",
                        "ts": int(time.time() * 1000),
                    }
            else:
                result = run_tool(tool_name, tool_args)
            result_text = dumps_tool_result(result)
            ok = not (isinstance(result, dict) and result.get("ok") is False) and not (
                isinstance(result, dict) and result.get("error")
            )
            if tool_name == "share_dialog" and isinstance(result, dict) and result.get("ok"):
                dialog_payload = _append_dialog(shared_dialogs, result)
                if dialog_payload:
                    yield {
                        "type": "dialog",
                        "track_id": dialog_payload["track_id"],
                        "dialog": dialog_payload,
                        "ts": int(time.time() * 1000),
                    }
            if tool_name == "share_chart" and isinstance(result, dict) and result.get("ok"):
                chart_payload = _append_chart(shared_charts, result)
                if chart_payload:
                    yield {
                        "type": "chart",
                        "chart_id": chart_payload["chart_id"],
                        "chart": chart_payload,
                        "ts": int(time.time() * 1000),
                    }
            if tool_name in {"save_note", "delete_note", "list_notes"} and isinstance(result, dict):
                if isinstance(result.get("notes"), list):
                    yield {
                        "type": "notes",
                        "notes": result["notes"],
                        "ts": int(time.time() * 1000),
                    }
            if tool_name == "share_dashboard" and isinstance(result, dict) and result.get("ok"):
                dash_payload = _append_dashboard(shared_dashboards, shared_charts, result)
                if dash_payload:
                    yield {
                        "type": "dashboard",
                        "dashboard_id": dash_payload["dashboard_id"],
                        "dashboard": dash_payload,
                        "ts": int(time.time() * 1000),
                    }
                    for chart in dash_payload.get("charts") or []:
                        if isinstance(chart, dict) and chart.get("chart_id"):
                            yield {
                                "type": "chart",
                                "chart_id": chart["chart_id"],
                                "chart": chart,
                                "ts": int(time.time() * 1000),
                            }
            analyze_label = "Разбираю, что получилось"
            if label.lower().startswith("ищу "):
                analyze_label = f"Смотрю результат: {label[4:].strip()}"
            elif label.lower().startswith("изучаю "):
                analyze_label = f"Разбираю: {label[7:].strip()}"
            elif tool_name == "share_dialog":
                analyze_label = "Проверяю, что диалог готов"
            elif tool_name == "share_chart":
                analyze_label = "Проверяю, что график готов"
            elif tool_name == "share_dashboard":
                analyze_label = "Проверяю, что дашборд готов"
            yield {
                "type": "tool_done",
                "status": "analyzing",
                "label": _sanitize_status(analyze_label) or STATUS_LABELS["analyzing"],
                "tool": tool_name,
                "ok": ok,
                "step": step_idx,
                "ts": int(time.time() * 1000),
            }
            steps.append(
                {
                    "step": step_idx,
                    "tool": tool_name,
                    "args": tool_args,
                    "result_preview": result_text[:4000],
                    "raw": raw[:2000],
                }
            )

            messages.append({"role": "assistant", "content": json.dumps(action, ensure_ascii=False)})
            sql_note = observe_sql(sql_state, tool_name, tool_args, result if isinstance(result, dict) else None)
            if sql_note:
                followup = f"Результат tool `{tool_name}`:\n{result_text}\n\n{sql_note}"
            else:
                followup = (
                    f"Результат tool `{tool_name}`:\n{result_text}\n\n"
                    'Продолжи исследование с {"status":"...","tool":"...","args":{...}} '
                    'или верни {"final":"..."}.'
                )
            if tool_name in {"share_dialog", "share_chart", "share_dashboard"} and isinstance(
                result, dict
            ) and result.get("ok"):
                followup += (
                    f"\nВставь маркер {result.get('chat_marker')} отдельной строкой "
                    "ровно в том месте ответа, где он нужен (можно в середине текста). "
                    "За ответ можно несколько маркеров."
                )
                if tool_name == "share_dashboard" and result.get("chart_markers"):
                    followup += (
                        " Либо вместо дашборда расставь отдельные графики: "
                        + ", ".join(str(m) for m in result.get("chart_markers") or [])
                    )
            messages.append({"role": "user", "content": followup})
        else:
            yield _status_event("thinking", step=max_steps + 1, label="Готовлю итоговый ответ")
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Лимит шагов исчерпан. Верни только "
                        '{"final":"краткий итог по уже полученным данным"}'
                    ),
                }
            )
            raw = chat_messages(messages)
            action = parse_agent_action(raw)
            draft_final = str(action.get("final") or raw or "").strip()
            steps.append(
                {"step": max_steps + 1, "final_draft": draft_final, "forced": True, "raw": raw}
            )
            messages.append({"role": "assistant", "content": raw})

        media_markers = []
        media_markers.extend(
            f"[[dialog:{d.get('track_id')}]]" for d in shared_dialogs if d.get("track_id")
        )
        media_markers.extend(
            f"[[dashboard:{d.get('dashboard_id')}]]"
            for d in shared_dashboards
            if d.get("dashboard_id")
        )
        covered_by_dashboard: set[str] = set()
        for dash in shared_dashboards:
            for cid in dash.get("chart_ids") or []:
                covered_by_dashboard.add(str(cid))
        media_markers.extend(
            f"[[chart:{c.get('chart_id')}]]"
            for c in shared_charts
            if c.get("chart_id") and str(c.get("chart_id")) not in covered_by_dashboard
        )
        if media_markers:
            missing = [m for m in media_markers if m not in (draft_final or "")]
            if missing:
                draft_final = _ensure_media_markers(
                    draft_final,
                    dialogs=shared_dialogs,
                    charts=shared_charts,
                    dashboards=shared_dashboards,
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "В итоговом ответе сохрани эти маркеры отдельными строками "
                            "там, где они нужны по смыслу (можно в середине текста): "
                            f"{', '.join(media_markers)}"
                        ),
                    }
                )

        researched_final = False
        sections_verified = 0
        if research_mode and draft_final:
            for event in iter_researcher(
                user_message=user_message,
                draft=draft_final,
                steps=steps,
                advanced=advanced_mode,
            ):
                if event.get("type") == "researcher_done":
                    draft_final = str(event.get("draft") or draft_final)
                    sections_verified = int(event.get("sections_verified") or 0)
                    logger.info(
                        "researcher_done chars=%s tasks=%s tools=%s sections_verified=%s",
                        len(draft_final),
                        len(event.get("task_results") or []),
                        event.get("tools_used"),
                        sections_verified,
                    )
                    for item in event.get("steps") or []:
                        steps.append(item)
                    researched_final = True
                    continue
                if event.get("type") == "dialog" and isinstance(event.get("dialog"), dict):
                    _append_dialog(shared_dialogs, event["dialog"])
                    yield event
                    continue
                if event.get("type") == "chart" and isinstance(event.get("chart"), dict):
                    _append_chart(shared_charts, event)
                    yield event
                    continue
                if event.get("type") == "dashboard" and isinstance(event.get("dashboard"), dict):
                    _append_dashboard(shared_dashboards, shared_charts, event)
                    yield event
                    continue
                yield event
            draft_final = _ensure_media_markers(
                draft_final,
                dialogs=shared_dialogs,
                charts=shared_charts,
                dashboards=shared_dashboards,
            )

        verified_final = False
        # Если advanced уже проверил каждый research-раздел — повторно не сжимаем весь отчёт.
        if (
            advanced_mode
            and draft_final
            and not advanced_reviewed
            and not (researched_final and sections_verified > 0)
        ):
            research_snapshot = draft_final if researched_final else ""
            for event in iter_supervisor(
                user_message=user_message,
                draft=draft_final,
                steps=steps,
                preserve_detail=researched_final,
                enrich_visuals=True,
            ):
                if event.get("type") == "supervisor_done":
                    candidate = str(event.get("draft") or draft_final)
                    if (
                        researched_final
                        and research_snapshot
                        and len(candidate) < int(len(research_snapshot) * 0.75)
                    ):
                        logger.warning(
                            "supervisor shrank research report %s -> %s; keeping research draft",
                            len(research_snapshot),
                            len(candidate),
                        )
                        draft_final = research_snapshot
                    else:
                        draft_final = candidate
                    for item in event.get("steps") or []:
                        steps.append(item)
                    verified_final = True
                    continue
                if event.get("type") == "dialog" and isinstance(event.get("dialog"), dict):
                    _append_dialog(shared_dialogs, event["dialog"])
                    yield event
                    continue
                if event.get("type") == "chart" and isinstance(event.get("chart"), dict):
                    _append_chart(shared_charts, event)
                    yield event
                    continue
                if event.get("type") == "dashboard" and isinstance(event.get("dashboard"), dict):
                    _append_dashboard(shared_dashboards, shared_charts, event)
                    yield event
                    continue
                yield event
            draft_final = _ensure_media_markers(
                draft_final,
                dialogs=shared_dialogs,
                charts=shared_charts,
                dashboards=shared_dashboards,
            )
        elif advanced_mode and researched_final and sections_verified > 0:
            verified_final = True
            logger.info(
                "skip full supervisor: %s research sections already verified",
                sections_verified,
            )

        # После research/supervisor не даём основной модели переписать ответ.
        lock_final = researched_final or verified_final
        final_answer = ""
        for event in _stream_final_answer(
            messages=messages,
            user_message=user_message,
            draft=draft_final,
            verified=lock_final,
        ):
            if event.get("type") == "answer":
                final_answer = _ensure_media_markers(
                    str(event.get("text") or ""),
                    dialogs=shared_dialogs,
                    charts=shared_charts,
                    dashboards=shared_dashboards,
                )
            else:
                yield event

        elapsed_ms = int(time.time() * 1000) - started_ms
        yield {
            "type": "final",
            "answer": final_answer,
            "dialogs": shared_dialogs,
            "charts": shared_charts,
            "dashboards": shared_dashboards,
            "steps": steps,
            "steps_count": len(steps),
            "elapsed_ms": elapsed_ms,
            "advanced": advanced_mode,
            "research": research_mode,
            **_usage_fields(),
        }
        yield {
            "type": "done",
            "steps_count": len(steps),
            "elapsed_ms": elapsed_ms,
            "advanced": advanced_mode,
            "research": research_mode,
            **_usage_fields(),
        }
    except Exception as exc:
        logger.exception("agent failed")
        elapsed_ms = int(time.time() * 1000) - started_ms
        yield {
            "type": "error",
            "message": str(exc),
            "elapsed_ms": elapsed_ms,
            **_usage_fields(),
        }
        yield {
            "type": "done",
            "steps_count": len(steps),
            "error": True,
            "elapsed_ms": elapsed_ms,
            **_usage_fields(),
        }
    finally:
        detach_usage_accumulator()
        bind_note_chat(None)


def run_agent(
    *,
    user_message: str,
    history: list[dict[str, str]] | None = None,
    advanced: bool = False,
    declined_advanced: bool = False,
    research: bool = False,
    declined_research: bool = False,
    chat_id: str | None = None,
) -> dict[str, Any]:
    final_payload: dict[str, Any] = {
        "answer": "",
        "steps": [],
        "steps_count": 0,
        "dialogs": [],
        "charts": [],
        "advanced": bool(advanced),
        "research": bool(research),
    }
    error: str | None = None
    for event in iter_agent(
        user_message=user_message,
        history=history,
        advanced=advanced,
        declined_advanced=declined_advanced,
        research=research,
        declined_research=declined_research,
        chat_id=chat_id,
    ):
        if event.get("type") == "final":
            final_payload = {
                "answer": event.get("answer") or "",
                "steps": event.get("steps") or [],
                "steps_count": event.get("steps_count") or 0,
                "dialogs": event.get("dialogs") or [],
                "charts": event.get("charts") or [],
                "advanced": bool(event.get("advanced")),
                "research": bool(event.get("research")),
            }
        elif event.get("type") == "error":
            error = str(event.get("message") or "agent error")
    if error and not final_payload.get("answer"):
        raise RuntimeError(error)
    return final_payload
