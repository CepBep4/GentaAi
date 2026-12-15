from __future__ import annotations

import json
from datetime import date, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from ..config_loader import load_config
from ..db import connect
from ..sql_guard import allowed_tables, validate_readonly_sql


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)


def run_sql(query: str) -> dict[str, Any]:
    cfg = load_config()
    agent = cfg.get("agent") or {}
    row_limit = int(agent.get("sql_row_limit") or 200)
    timeout_ms = int(agent.get("sql_timeout_ms") or 15000)
    tables = allowed_tables(cfg.get("allowed_tables"))

    try:
        sql = validate_readonly_sql(query, tables=tables, row_limit=row_limit)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    try:
        with connect() as conn:
            conn.execute(f"SET LOCAL statement_timeout = {timeout_ms}")
            result = conn.execute(sql)
            rows = result.fetchall()
            columns = [desc.name for desc in (result.description or [])]
    except Exception as exc:
        return {"ok": False, "error": f"SQL execution failed: {exc}", "sql": sql}

    payload_rows = [{col: _jsonable(row.get(col)) for col in columns} for row in rows]
    preview = payload_rows[:50]
    return {
        "ok": True,
        "sql": sql,
        "columns": columns,
        "row_count": len(payload_rows),
        "rows": preview,
        "truncated": len(payload_rows) > len(preview),
        "note": "Показаны первые 50 строк результата (если их больше).",
    }


def dumps_tool_result(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


def observe_sql(
    state: dict[str, str],
    tool_name: str,
    tool_args: dict[str, Any] | None,
    result: dict[str, Any] | None,
) -> str:
    """Запомнить, надо ли переспросить базу, и вернуть указание модели.

    Ошибка или пустой срез сами по себе не ответ. Пока state['block'] не пустой,
    финальный текст отдавать нельзя: сначала другой запрос или схема.
    """
    if tool_name == "describe_table" and state.get("block") == "empty":
        state["block"] = ""
        state["note"] = ""
        return ""
    if tool_name != "run_sql":
        return ""

    query = " ".join(str((tool_args or {}).get("query") or "").split())
    payload = result if isinstance(result, dict) else {}
    failed = payload.get("ok") is False or bool(payload.get("error"))
    empty = payload.get("ok") is True and int(payload.get("row_count") or 0) == 0
    previous = state.get("block") or ""
    previous_query = state.get("query") or ""

    if failed:
        err = str(payload.get("error") or "запрос не выполнен")
        note = (
            "Запрос в базу не выполнен. Пользователю это не ответ.\n"
            f"Ошибка: {err}\n"
            "Разбери, что в запросе не так, исправь и снова вызови run_sql. "
            "Тот же текст не повторяй. Если неясно, какого поля нет — describe_table, "
            "затем другой запрос. Не возвращай final, пока новый запрос не пройдёт."
        )
        state["block"] = "error"
        state["query"] = query
        state["note"] = note
        return note

    if empty:
        changed = bool(query) and query != previous_query
        if previous == "empty" and changed:
            state["block"] = ""
            state["query"] = query
            state["note"] = ""
            return ""
        note = (
            "Запрос выполнился и вернул 0 строк. Это ещё не значит, что данных нет: "
            "часто виноват фильтр, пустое поле или неверная дата.\n"
            "Проверь срез другим запросом или через describe_table. "
            "Не возвращай final, пока не посмотришь, почему пусто."
        )
        state["block"] = "empty"
        state["query"] = query
        state["note"] = note
        return note

    state["block"] = ""
    state["query"] = query
    state["note"] = ""
    return ""
