#!/usr/bin/env python3
"""Quick smoke for SQL guard + tools without full LLM loop."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.tools.registry import run_tool  # noqa: E402


def main() -> None:
    print("== domain_glossary ==")
    g = run_tool("domain_glossary", {})
    print("ok" if g.get("glossary") else g)

    print("== list_tables ==")
    tables = run_tool("list_tables", {})
    print(json.dumps(tables, ensure_ascii=False))

    print("== describe_table(mvr_call_metrics) ==")
    desc = run_tool("describe_table", {"table": "mvr_call_metrics"})
    print("columns", len(desc.get("columns") or []))

    print("== run_sql counts ==")
    sql = """
    SELECT
      date_trunc('month', created_at)::date AS month,
      COUNT(*) AS calls
    FROM calls
    WHERE created_at >= date_trunc('month', NOW()) - INTERVAL '2 months'
    GROUP BY 1
    ORDER BY 1
    """
    result = run_tool("run_sql", {"query": sql})
    print(json.dumps(result, ensure_ascii=False, indent=2)[:2000])

    print("== run_sql payments sample ==")
    pay = run_tool(
        "run_sql",
        {
            "query": """
            SELECT
              COUNT(*) AS with_payment_date
            FROM calls
            WHERE created_at >= date_trunc('month', NOW()) - INTERVAL '1 month'
              AND COALESCE(
                metadata->'debt_state'->>'payment_date',
                metadata->'payment_state'->>'payment_date',
                metadata->'metadata'->'debt_state'->>'payment_date',
                metadata->'metadata'->'payment_state'->>'payment_date'
              ) IS NOT NULL
            """
        },
    )
    print(json.dumps(pay, ensure_ascii=False, indent=2)[:1500])


if __name__ == "__main__":
    main()
