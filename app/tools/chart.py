from __future__ import annotations

import secrets
from typing import Any

_ALLOWED_TYPES = {"donut", "pie", "bar", "hline", "line", "curve"}
_TYPE_ALIASES = {
    "circle": "donut",
    "doughnut": "donut",
    "кольцевая": "donut",
    "круговая": "pie",
    "pie_chart": "pie",
    "bars": "bar",
    "column": "bar",
    "columns": "bar",
    "столбцы": "bar",
    "столбчатая": "bar",
    "horizontal": "hline",
    "hbar": "hline",
    "горизонтальная": "hline",
    "polyline": "line",
    "broken": "line",
    "ломаная": "line",
    "ломанная": "line",
    "линейная": "line",
    "line_chart": "line",
    "smooth": "curve",
    "spline": "curve",
    "кривая": "curve",
    "сглаженная": "curve",
}

# Палитра в духе отчётов NAST (зелёный / янтарный / синий / …)
_PALETTE = [
    "#16a34a",
    "#f59e0b",
    "#3b82f6",
    "#ef4444",
    "#8b5cf6",
    "#06b6d4",
    "#ec4899",
    "#84cc16",
    "#64748b",
    "#0f766e",
]


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        text = str(value).strip().replace(" ", "").replace(",", ".")
        try:
            return float(text)
        except (TypeError, ValueError):
            return None


def _normalize_type(value: Any) -> str | None:
    raw = str(value or "").strip().lower()
    if not raw:
        return None
    raw = _TYPE_ALIASES.get(raw, raw)
    if raw in _ALLOWED_TYPES:
        return raw
    return None


def _extract_items(args: dict[str, Any]) -> list[dict[str, Any]]:
    raw = (
        args.get("items")
        or args.get("slices")
        or args.get("bars")
        or args.get("data")
        or args.get("points")
        or []
    )
    if isinstance(raw, dict):
        # {"Обещание": 10, "Отказ": 5}
        raw = [{"label": k, "value": v} for k, v in raw.items()]
    if not isinstance(raw, list):
        return []

    items: list[dict[str, Any]] = []
    for idx, row in enumerate(raw):
        if isinstance(row, (list, tuple)) and len(row) >= 2:
            label, value = row[0], row[1]
            color = row[2] if len(row) >= 3 else None
        elif isinstance(row, dict):
            label = row.get("label") or row.get("name") or row.get("key") or row.get("title")
            value = row.get("value") if "value" in row else row.get("count", row.get("y"))
            color = row.get("color") or row.get("colour")
        else:
            continue
        num = _as_float(value)
        if num is None:
            continue
        text = str(label or f"Категория {idx + 1}").strip() or f"Категория {idx + 1}"
        item: dict[str, Any] = {"label": text[:80], "value": round(num, 4)}
        if color and str(color).startswith("#") and len(str(color)) in {4, 7}:
            item["color"] = str(color)
        items.append(item)
        if len(items) >= 32:
            break
    return items


def _assign_colors(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        row = dict(item)
        if not row.get("color"):
            row["color"] = _PALETTE[idx % len(_PALETTE)]
        out.append(row)
    return out


def _build_chart_payload(args: dict[str, Any]) -> dict[str, Any]:
    ctype = _normalize_type(args.get("chart_type") or args.get("type") or "donut")
    if not ctype:
        return {
            "ok": False,
            "error": "Неизвестный тип графика. Допустимо: donut, pie, bar, hline, line, curve.",
        }

    parsed = _extract_items(args)
    if len(parsed) < 1:
        return {
            "ok": False,
            "error": (
                "Нужны данные: items=[{label, value}, ...] "
                "(или slices/bars/data/points)."
            ),
        }

    series_types = {"line", "curve"}
    if ctype in series_types and len(parsed) < 2:
        return {"ok": False, "error": "Для line/curve нужно минимум 2 точки."}

    # Для долей/столбцов отрицательные значения не допускаем.
    if ctype not in series_types and any(item["value"] < 0 for item in parsed):
        return {"ok": False, "error": "Для donut/pie/bar/hline значения должны быть ≥ 0."}
    if ctype not in series_types and sum(item["value"] for item in parsed) <= 0:
        return {"ok": False, "error": "Сумма значений должна быть больше 0."}

    parsed = _assign_colors(parsed)
    chart_id = f"c{secrets.token_hex(4)}"
    title_text = str(args.get("title") or args.get("name") or "").strip()[:120]
    unit_text = str(args.get("unit") or "").strip()[:16]
    center = str(args.get("center_label") or args.get("center") or "").strip()[:40]

    total = sum(item["value"] for item in parsed)
    for item in parsed:
        item["pct"] = round(100.0 * item["value"] / total, 1) if total else 0.0

    if not center and ctype in {"donut", "pie"}:
        if unit_text:
            center = f"{_fmt_num(total)} {unit_text}".strip()
        else:
            center = _fmt_num(total)

    # Для line/curve одна основная линия — цвет первой точки (или переданный stroke).
    stroke = str(args.get("stroke") or args.get("line_color") or "").strip()
    if not (stroke.startswith("#") and len(stroke) in {4, 7}):
        stroke = parsed[0].get("color") if parsed else "#3b82f6"

    chart = {
        "chart_id": chart_id,
        "title": title_text or "Диаграмма",
        "chart_type": ctype,
        "unit": unit_text,
        "center_label": center,
        "total": round(total, 4),
        "items": parsed,
        "stroke": stroke,
    }
    return {"ok": True, "chart": chart, "chart_id": chart_id}


def share_chart(
    *,
    title: str = "",
    chart_type: str = "donut",
    items: Any = None,
    unit: str = "",
    center_label: str = "",
    **extra: Any,
) -> dict[str, Any]:
    """Подготовить график для вставки в чат (как donut/bar в отчётах)."""
    args = {
        "title": title,
        "chart_type": chart_type,
        "items": items,
        "unit": unit,
        "center_label": center_label,
        **extra,
    }
    built = _build_chart_payload(args)
    if not built.get("ok"):
        return built

    chart = built["chart"]
    chart_id = built["chart_id"]
    marker = f"[[chart:{chart_id}]]"
    return {
        "ok": True,
        "type": "chart",
        "chart_id": chart_id,
        "chart": chart,
        "chat_marker": marker,
        "instruction": (
            "Вставь маркер в final РОВНО в том месте ответа, где нужен график "
            f"(можно в середине текста): {marker}\n"
            "Можно несколько графиков за один ответ — вызывай share_chart несколько раз "
            "и расставляй маркеры по тексту. Не описывай технические поля."
        ),
    }


def share_dashboard(
    *,
    title: str = "",
    charts: Any = None,
    **extra: Any,
) -> dict[str, Any]:
    """Несколько графиков одним блоком-дашбордом для вставки в чат."""
    raw_charts = charts if charts is not None else extra.get("items") or extra.get("panels") or []
    if isinstance(raw_charts, dict):
        raw_charts = [raw_charts]
    if not isinstance(raw_charts, list) or not raw_charts:
        return {
            "ok": False,
            "error": "Нужен список charts=[{title, chart_type, items}, ...].",
        }

    built_charts: list[dict[str, Any]] = []
    for row in raw_charts[:8]:
        if not isinstance(row, dict):
            continue
        built = _build_chart_payload(row)
        if built.get("ok") and isinstance(built.get("chart"), dict):
            built_charts.append(built["chart"])

    if len(built_charts) < 1:
        return {"ok": False, "error": "Не удалось собрать ни одного графика для дашборда."}

    dashboard_id = f"d{secrets.token_hex(4)}"
    marker = f"[[dashboard:{dashboard_id}]]"
    title_text = str(title or extra.get("name") or "").strip()[:120] or "Дашборд"
    dashboard = {
        "dashboard_id": dashboard_id,
        "title": title_text,
        "chart_ids": [c["chart_id"] for c in built_charts],
        "charts": built_charts,
    }
    chart_markers = [f"[[chart:{c['chart_id']}]]" for c in built_charts]
    return {
        "ok": True,
        "type": "dashboard",
        "dashboard_id": dashboard_id,
        "dashboard": dashboard,
        "charts": built_charts,
        "chat_marker": marker,
        "chart_markers": chart_markers,
        "instruction": (
            "Вставь маркер дашборда в нужное место ответа (можно в середине):\n"
            f"{marker}\n"
            "Либо расставь отдельные графики по тексту маркерами:\n"
            + "\n".join(chart_markers)
        ),
    }


def _fmt_num(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return f"{int(round(value)):,}".replace(",", " ")
    return f"{value:.1f}".replace(".", ",")
