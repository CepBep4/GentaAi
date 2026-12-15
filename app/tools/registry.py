from __future__ import annotations

from typing import Any, Callable

from .chart import share_chart, share_dashboard
from .dialog import share_dialog
from .dialog_analysis import analyze_dialogs
from .glossary import domain_glossary
from .notes import delete_note, list_notes, save_note
from .schema import describe_table, list_tables
from .sql import run_sql


TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "compress_context",
        "description": (
            "Сжатие контекста. Вызывай, когда окно почти заполнено или история мешает. "
            "Ранняя переписка сворачивается в резюме, последние реплики остаются. "
            "Сообщения в чате у пользователя не удаляются."
        ),
        "args": {},
    },
    {
        "name": "list_notes",
        "description": "Заметки этого чата: факты, которые нужно помнить между вопросами.",
        "args": {},
    },
    {
        "name": "save_note",
        "description": (
            "Создать или обновить заметку чата. Один title — одна заметка. "
            "Пиши короткий факт: период, фильтр, договорённость, вывод. "
            "Не клади SQL и сырые таблицы."
        ),
        "args": {"title": "короткий заголовок", "text": "текст заметки"},
    },
    {
        "name": "delete_note",
        "description": "Удалить заметку чата по заголовку, если она устарела.",
        "args": {"title": "заголовок заметки"},
    },
    {
        "name": "analyze_dialogs",
        "description": (
            "Какие слои есть у звонка и что из них можно вывести: "
            "попытка связи, текст разговора, разбор ИИ, долговые метаданные. "
            "Вызывай перед вопросом про звонок или диалог."
        ),
        "args": {},
    },
    {
        "name": "domain_glossary",
        "description": "Словарь домена NAST: таблицы, сборы, статусы, как считать оплаты.",
        "args": {},
    },
    {
        "name": "list_tables",
        "description": "Список разрешённых таблиц в Postgres.",
        "args": {},
    },
    {
        "name": "describe_table",
        "description": "Колонки и индексы одной таблицы.",
        "args": {"table": "имя таблицы, например mvr_call_metrics"},
    },
    {
        "name": "run_sql",
        "description": "Выполнить read-only SQL (только SELECT/WITH) по allowlist таблиц.",
        "args": {"query": "SQL-запрос"},
    },
    {
        "name": "share_dialog",
        "description": (
            "Дать пользователю прослушать конкретный диалог прямо в чате. "
            "Нужен track_id звонка. В final вставь chat_marker из результата."
        ),
        "args": {"track_id": "идентификатор звонка, например 20260903_1"},
    },
    {
        "name": "share_chart",
        "description": (
            "Показать пользователю график в чате (как в отчётах): "
            "donut/pie/bar/hline/line(ломаная)/curve(кривая). "
            "Передай title, chart_type и items=[{label,value},...]. "
            "Можно вызывать несколько раз за диалог. "
            "В final вставь chat_marker в нужном месте ответа (можно в середине)."
        ),
        "args": {
            "title": "заголовок графика",
            "chart_type": "donut|pie|bar|hline|line|curve",
            "items": "[{label, value}, ...] или {label: value}",
            "unit": "шт|%|₽ — подпись единиц",
            "center_label": "текст в центре donut/pie (необязательно)",
        },
    },
    {
        "name": "share_dashboard",
        "description": (
            "Показать блок из нескольких графиков одним дашбордом. "
            "Передай title и charts=[{title, chart_type, items}, ...]. "
            "В final вставь chat_marker в нужном месте (можно в середине); "
            "или расставь отдельные [[chart:ID]] по тексту."
        ),
        "args": {
            "title": "заголовок дашборда",
            "charts": "[{title, chart_type, items, unit?}, ...]",
        },
    },
]


_HANDLERS: dict[str, Callable[..., dict[str, Any]]] = {
    "list_notes": lambda **_: list_notes(),
    "save_note": lambda **kwargs: save_note(
        title=str(kwargs.get("title") or kwargs.get("name") or ""),
        text=str(kwargs.get("text") or kwargs.get("body") or kwargs.get("content") or ""),
    ),
    "delete_note": lambda **kwargs: delete_note(
        title=str(kwargs.get("title") or kwargs.get("name") or "")
    ),
    "analyze_dialogs": lambda **_: analyze_dialogs(),
    "domain_glossary": lambda **_: domain_glossary(),
    "list_tables": lambda **_: list_tables(),
    "describe_table": lambda **kwargs: describe_table(str(kwargs.get("table") or "")),
    "run_sql": lambda **kwargs: run_sql(str(kwargs.get("query") or "")),
    "share_dialog": lambda **kwargs: share_dialog(str(kwargs.get("track_id") or "")),
    "share_chart": lambda **kwargs: share_chart(
        title=str(kwargs.get("title") or kwargs.get("name") or ""),
        chart_type=str(kwargs.get("chart_type") or kwargs.get("type") or "donut"),
        items=(
            kwargs.get("items")
            if kwargs.get("items") is not None
            else kwargs.get("slices")
            if kwargs.get("slices") is not None
            else kwargs.get("bars")
            if kwargs.get("bars") is not None
            else kwargs.get("data")
        ),
        unit=str(kwargs.get("unit") or ""),
        center_label=str(kwargs.get("center_label") or kwargs.get("center") or ""),
    ),
    "share_dashboard": lambda **kwargs: share_dashboard(
        title=str(kwargs.get("title") or kwargs.get("name") or ""),
        charts=(
            kwargs.get("charts")
            if kwargs.get("charts") is not None
            else kwargs.get("items")
            if kwargs.get("items") is not None
            else kwargs.get("panels")
        ),
    ),
}


def run_tool(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    handler = _HANDLERS.get(name)
    if handler is None:
        return {"error": f"Unknown tool: {name}", "available": [t["name"] for t in TOOL_SPECS]}
    try:
        return handler(**(args or {}))
    except TypeError as exc:
        return {"error": f"Bad args for {name}: {exc}"}
    except Exception as exc:
        return {"error": f"Tool {name} failed: {exc}"}
