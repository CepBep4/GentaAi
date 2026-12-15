from __future__ import annotations

from typing import Any

from ..config_loader import load_config
from ..db import connect
from ..sql_guard import allowed_tables


def _tables() -> set[str]:
    return allowed_tables(load_config().get("allowed_tables"))


def list_tables() -> dict[str, Any]:
    names = sorted(_tables())
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public'
              AND table_type = 'BASE TABLE'
              AND table_name = ANY(%s)
            ORDER BY table_name
            """,
            (names,),
        ).fetchall()
    existing = [str(row["table_name"]) for row in rows]
    return {
        "allowed": names,
        "existing": existing,
        "hint": "Для деталей колонок вызови describe_table",
    }


def describe_table(table: str) -> dict[str, Any]:
    name = str(table or "").strip().lower()
    if name not in _tables():
        return {"error": f"Таблица '{table}' вне allowlist", "allowed": sorted(_tables())}

    with connect() as conn:
        cols = conn.execute(
            """
            SELECT
              column_name,
              data_type,
              is_nullable,
              column_default
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = %s
            ORDER BY ordinal_position
            """,
            (name,),
        ).fetchall()
        indexes = conn.execute(
            """
            SELECT indexname, indexdef
            FROM pg_indexes
            WHERE schemaname = 'public' AND tablename = %s
            ORDER BY indexname
            """,
            (name,),
        ).fetchall()

    return {
        "table": name,
        "columns": cols,
        "indexes": indexes,
    }
