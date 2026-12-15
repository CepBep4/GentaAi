from __future__ import annotations

import re
from typing import Iterable

_FORBIDDEN = re.compile(
    r"\b("
    r"insert|update|delete|drop|alter|create|truncate|grant|revoke|comment|"
    r"copy|call|do|execute|refresh|reindex|vacuum|analyze|cluster|"
    r"security|set\s+role|set\s+session|reset|listen|notify|load|"
    r"into\s+outfile|into\s+dumpfile"
    r")\b",
    re.IGNORECASE,
)

_MULTI_STATEMENT = re.compile(r";\s*\S")
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT = re.compile(r"--[^\n]*")
_DOLLAR_TAG = re.compile(
    r"\$([A-Za-z_][A-Za-z0-9_]*)\$.*?\$\1\$",
    re.DOTALL,
)
_DOLLAR_PLAIN = re.compile(r"\$\$.*?\$\$", re.DOTALL)
_QUOTED = re.compile(r"'(?:''|\\'|[^'])*'")


def _mask_literals(sql: str) -> str:
    """Убрать комментарии и строковые литералы перед проверкой ключевых слов.

    Значение 'drop' в фильтре — не команда DROP. Сам запрос при этом не меняется.
    """
    text = _BLOCK_COMMENT.sub(" ", sql)
    text = _LINE_COMMENT.sub(" ", text)
    text = _DOLLAR_TAG.sub(" ", text)
    text = _DOLLAR_PLAIN.sub(" ", text)
    text = _QUOTED.sub(" ", text)
    return text


def allowed_tables(config_tables: Iterable[str] | None) -> set[str]:
    return {str(name).strip().lower() for name in (config_tables or []) if str(name).strip()}


def normalize_sql(sql: str) -> str:
    text = (sql or "").strip()
    if text.endswith(";"):
        text = text[:-1].strip()
    return text


def validate_readonly_sql(sql: str, *, tables: set[str], row_limit: int) -> str:
    text = normalize_sql(sql)
    if not text:
        raise ValueError("Пустой SQL")
    if _MULTI_STATEMENT.search(text):
        raise ValueError("Разрешён только один SQL-запрос")
    if text.count(";") > 0:
        raise ValueError("Точка с запятой внутри запроса запрещена")

    compact = re.sub(r"\s+", " ", text).strip()
    lowered = compact.lower()
    if not (lowered.startswith("select") or lowered.startswith("with")):
        raise ValueError("Разрешены только SELECT / WITH")
    policy = re.sub(r"\s+", " ", _mask_literals(lowered)).strip()
    forbidden = _FORBIDDEN.search(policy)
    if forbidden:
        raise ValueError(
            "Запрос содержит запрещённую операцию "
            f"«{forbidden.group(1)}». Убери её и повтори SELECT."
        )
    if " for update" in f" {policy} " or policy.endswith(" for update"):
        raise ValueError("FOR UPDATE запрещён")

    cte_names = {
        match.group(1).lower()
        for match in re.finditer(
            r"(?:with|,)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+as\s*\(",
            text,
            re.IGNORECASE,
        )
    }
    referenced = {
        match.group(1).lower()
        for match in re.finditer(r"\b(?:from|join)\s+([a-zA-Z_][a-zA-Z0-9_]*)", text, re.IGNORECASE)
    }
    unknown = sorted(name for name in referenced if name not in tables and name not in cte_names)
    if unknown:
        raise ValueError(f"Таблицы вне allowlist: {', '.join(unknown)}")

    # Always wrap to enforce a hard row cap even if LIMIT is only inside a CTE.
    text = (
        "SELECT * FROM (\n"
        f"{text}\n"
        f") AS genta_readonly_q LIMIT {int(row_limit)}"
    )
    return text
