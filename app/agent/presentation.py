from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from typing import Any

from ..llm.ollama import chat_messages
from .parse import _extract_json_object

logger = logging.getLogger("genta.presentation")

_LAYOUTS = {
    "title",
    "section",
    "text",
    "chart",
    "text_chart",
    "charts",
    "html",
    "kpi",
    "closing",
    # aliases from older prompts
    "bullets",
    "split",
}

_OUTLINE_PROMPT = """Ты — режиссёр презентации Neuro-AST.
По ответу аналитика и каталогу графиков составь ТОЛЬКО каркас слайдов (без полного текста).

Верни JSON без markdown:
{
  "deck_title": "Короткое название",
  "slides": [
    {
      "layout": "title|section|text|chart|text_chart|charts|html|kpi|closing",
      "title": "Рабочий заголовок",
      "goal": "Что должен донести слайд (1 предложение)",
      "chart_ids": ["id1"]
    }
  ]
}

Правила:
1) 6–14 слайдов. Первый = title, последний = closing.
2) Не пиши bullets/html/полный текст — только каркас.
3) chart_ids — только id из каталога. Пустой массив, если графиков нет.
4) Выбирай layout по смыслу:
   - text — только текст/тезисы
   - chart — один крупный график (можно короткий title/note)
   - text_chart — текст + один график
   - charts — 2 графика рядом
   - html — акцентный блок (kpi/callout/подсветки) без выдуманных цифр
   - kpi — 2–4 ключевых показателя
   - section — разделитель раздела
5) Не пропускай важные цифры/выводы из ответа: распредели их по слайдам в goal.
6) Без LaTeX и без [[chart:...]].
"""

_SLIDE_PROMPT = """Ты — автор одного слайда презентации Neuro-AST.
Заполни ТОЛЬКО этот слайд. Опирайся на полный ответ, историю чата, каталог графиков и соседние слайды.

Верни JSON без markdown:
{
  "layout": "title|section|text|chart|text_chart|charts|html|kpi|closing",
  "title": "Заголовок",
  "subtitle": "опционально",
  "bullets": ["тезис 1", "тезис 2"],
  "html": "<div class=\\"assistant-callout\\">...</div> или пусто",
  "chart_ids": ["id"],
  "kpis": [{"label":"Сборы","value":"1.2 млн","tone":"good|bad|warn|neutral"}],
  "note": "короткая подпись"
}

Правила:
1) Не выдумывай цифры — только из ответа/истории/каталога.
2) layout должен соответствовать назначению слайда (goal) и доступным графикам.
3) Если layout=chart / text_chart / charts — chart_ids ОБЯЗАТЕЛЬНЫ и только из каталога.
   Нет подходящих графиков → смени layout на text (не оставляй пустой график).
4) layout=chart — ровно 1 chart_id, минимум текста.
5) layout=text_chart — 3–5 bullets + ровно 1 chart_id.
6) layout=charts — ровно 2 chart_ids.
7) layout=html — безопасный HTML (assistant-hl / callout / kpi-row), цифры только из данных.
8) layout=text — 3–6 коротких bullets, без воды и без «Нет данных».
9) Учти already_filled_slides: не повторяй те же тезисы/графики без нужды.
10) Деловой русский, без капса NEURO-AST, без [[marker]].
"""


def _catalog(charts: list[dict[str, Any]] | None, dashboards: list[dict[str, Any]] | None) -> dict[str, Any]:
    chart_items: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add_chart(item: dict[str, Any]) -> None:
        cid = str(item.get("chart_id") or "").strip()
        if not cid or cid in seen:
            return
        seen.add(cid)
        chart_items.append(
            {
                "chart_id": cid,
                "title": str(item.get("title") or ""),
                "chart_type": str(item.get("chart_type") or ""),
                "unit": str(item.get("unit") or ""),
                "items": [
                    {"label": str(x.get("label") or ""), "value": x.get("value")}
                    for x in (item.get("items") or [])[:12]
                    if isinstance(x, dict)
                ],
            }
        )

    for item in charts or []:
        if isinstance(item, dict):
            add_chart(item)

    dash_items = []
    for dash in dashboards or []:
        if not isinstance(dash, dict) or not dash.get("dashboard_id"):
            continue
        embedded: list[str] = []
        for c in dash.get("charts") or []:
            if isinstance(c, dict) and c.get("chart_id"):
                add_chart(c)
                embedded.append(str(c.get("chart_id")))
        for cid in dash.get("chart_ids") or []:
            s = str(cid)
            if s not in embedded:
                embedded.append(s)
        dash_items.append(
            {
                "dashboard_id": str(dash.get("dashboard_id")),
                "title": str(dash.get("title") or ""),
                "chart_ids": embedded,
            }
        )
    return {"charts": chart_items, "dashboards": dash_items}


def _history_brief(history: list[dict[str, str]] | None) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for item in history or []:
        role = str(item.get("role") or "").strip().lower()
        text = str(item.get("content") or item.get("text") or "").strip()
        if role not in {"user", "assistant"} or not text:
            continue
        out.append({"role": role, "content": text[:4000]})
    return out[-12:]


def _fallback_outline(answer: str, catalog: dict[str, Any]) -> dict[str, Any]:
    text = re.sub(r"\[\[(?:dialog|chart|dashboard):[^\]]+\]\]", "", answer or "")
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    title = paragraphs[0][:80] if paragraphs else "Аналитический разбор"
    slides: list[dict[str, Any]] = [
        {
            "layout": "title",
            "title": title,
            "goal": "Открыть тему презентации",
            "chart_ids": [],
        }
    ]
    for para in paragraphs[1:5]:
        line = para.split("\n")[0].strip()[:70]
        slides.append(
            {
                "layout": "text",
                "title": line or "Ключевые выводы",
                "goal": f"Раскрыть: {line or para[:80]}",
                "chart_ids": [],
            }
        )
    charts = catalog.get("charts") or []
    if len(charts) >= 2:
        slides.append(
            {
                "layout": "charts",
                "title": "Сравнение",
                "goal": "Показать два ключевых графика",
                "chart_ids": [charts[0]["chart_id"], charts[1]["chart_id"]],
            }
        )
    for chart in charts[:3]:
        slides.append(
            {
                "layout": "chart",
                "title": chart.get("title") or "График",
                "goal": f"Показать график {chart.get('title') or chart.get('chart_id')}",
                "chart_ids": [chart["chart_id"]],
            }
        )
    slides.append(
        {
            "layout": "closing",
            "title": "Спасибо",
            "goal": "Закрыть презентацию",
            "chart_ids": [],
        }
    )
    return {"deck_title": title, "slides": slides}


def _normalize_layout(value: str) -> str:
    layout = str(value or "text").strip().lower()
    aliases = {
        "bullets": "text",
        "split": "text_chart",
    }
    layout = aliases.get(layout, layout)
    if layout not in _LAYOUTS - {"bullets", "split"}:
        return "text"
    return layout


def _filter_chart_ids(raw_ids: Any, known: set[str], limit: int = 4) -> list[str]:
    out: list[str] = []
    for cid in raw_ids or []:
        s = str(cid).strip()
        if s in known and s not in out:
            out.append(s)
        if len(out) >= limit:
            break
    return out


def _normalize_outline(data: dict[str, Any], catalog: dict[str, Any], answer: str) -> dict[str, Any]:
    known = {str(c.get("chart_id")) for c in (catalog.get("charts") or [])}
    slides_in = data.get("slides") if isinstance(data.get("slides"), list) else []
    slides: list[dict[str, Any]] = []
    for raw in slides_in:
        if not isinstance(raw, dict):
            continue
        layout = _normalize_layout(str(raw.get("layout") or "text"))
        chart_ids = _filter_chart_ids(raw.get("chart_ids"), known, 4)
        single = raw.get("chart_id")
        if single:
            chart_ids = _filter_chart_ids([*chart_ids, single], known, 4)
        slides.append(
            {
                "layout": layout,
                "title": str(raw.get("title") or "").strip()[:120],
                "goal": str(raw.get("goal") or raw.get("subtitle") or "").strip()[:240],
                "chart_ids": chart_ids,
            }
        )
    if not slides:
        return _fallback_outline(answer, catalog)
    if slides[0]["layout"] != "title":
        slides.insert(
            0,
            {
                "layout": "title",
                "title": str(data.get("deck_title") or slides[0].get("title") or "Аналитический разбор"),
                "goal": "Открыть тему",
                "chart_ids": [],
            },
        )
    if slides[-1]["layout"] != "closing":
        slides.append(
            {
                "layout": "closing",
                "title": "Спасибо",
                "goal": "Закрыть презентацию",
                "chart_ids": [],
            }
        )
    return {
        "deck_title": str(data.get("deck_title") or slides[0].get("title") or "Презентация").strip()[:120],
        "slides": slides[:16],
    }


def _normalize_slide(
    raw: dict[str, Any],
    *,
    outline_slide: dict[str, Any],
    known: set[str],
) -> dict[str, Any]:
    layout = _normalize_layout(str(raw.get("layout") or outline_slide.get("layout") or "text"))
    chart_ids = _filter_chart_ids(raw.get("chart_ids") or outline_slide.get("chart_ids"), known, 4)
    single = raw.get("chart_id")
    if single:
        chart_ids = _filter_chart_ids([*chart_ids, single], known, 4)

    # Добиваем графики из каркаса/каталога, если модель забыла id.
    if layout in {"chart", "text_chart"} and not chart_ids:
        chart_ids = _filter_chart_ids(outline_slide.get("chart_ids"), known, 1)
    if layout == "charts" and len(chart_ids) < 2:
        chart_ids = _filter_chart_ids(
            list(chart_ids) + list(outline_slide.get("chart_ids") or []) + sorted(known),
            known,
            2,
        )

    if layout == "chart":
        chart_ids = chart_ids[:1]
        if not chart_ids:
            layout = "text"
    elif layout == "text_chart":
        chart_ids = chart_ids[:1]
        if not chart_ids:
            layout = "text"
    elif layout == "charts":
        chart_ids = chart_ids[:2]
        if len(chart_ids) == 1:
            layout = "chart"
        elif not chart_ids:
            layout = "text"

    bullets = [str(b).strip() for b in (raw.get("bullets") or []) if str(b).strip()][:8]
    html = str(raw.get("html") or "").strip()
    if html:
        # keep only simple tags; frontend still sanitizes
        html = html[:4000]
    kpis = []
    for kpi in raw.get("kpis") or []:
        if not isinstance(kpi, dict):
            continue
        label = str(kpi.get("label") or "").strip()
        value = str(kpi.get("value") or "").strip()
        if not label or not value:
            continue
        tone = str(kpi.get("tone") or "neutral").lower()
        if tone not in {"good", "bad", "warn", "neutral"}:
            tone = "neutral"
        kpis.append({"label": label[:80], "value": value[:80], "tone": tone})
    return {
        "layout": layout,
        "title": str(raw.get("title") or outline_slide.get("title") or "").strip()[:120],
        "subtitle": str(raw.get("subtitle") or "").strip()[:180],
        "bullets": bullets,
        "html": html,
        "chart_ids": chart_ids,
        "chart_id": chart_ids[0] if chart_ids else None,
        "kpis": kpis[:4],
        "note": str(raw.get("note") or "").strip()[:240],
        "goal": str(outline_slide.get("goal") or "").strip()[:240],
    }


def _fallback_fill_slide(outline_slide: dict[str, Any], answer: str, known: set[str]) -> dict[str, Any]:
    text = re.sub(r"\[\[(?:dialog|chart|dashboard):[^\]]+\]\]", "", answer or "")
    text = re.sub(r"<[^>]+>", " ", text)
    lines = [ln.strip("•- \t") for ln in text.splitlines() if ln.strip()][:6]
    return _normalize_slide(
        {
            "layout": outline_slide.get("layout") or "text",
            "title": outline_slide.get("title") or "Слайд",
            "subtitle": "",
            "bullets": lines[1:6] if len(lines) > 1 else lines[:4],
            "html": "",
            "chart_ids": outline_slide.get("chart_ids") or [],
            "kpis": [],
            "note": "",
        },
        outline_slide=outline_slide,
        known=known,
    )


def design_outline(
    *,
    answer: str,
    charts: list[dict[str, Any]] | None = None,
    dashboards: list[dict[str, Any]] | None = None,
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    catalog = _catalog(charts, dashboards)
    payload = {
        "answer": (answer or "")[:12000],
        "history": _history_brief(history),
        "catalog": catalog,
    }
    messages = [
        {"role": "system", "content": _OUTLINE_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    try:
        raw = chat_messages(messages, think=False)
        parsed = _extract_json_object(raw) or {}
        if not isinstance(parsed, dict) or not parsed.get("slides"):
            logger.warning("presentation outline fallback")
            return _normalize_outline(_fallback_outline(answer, catalog), catalog, answer)
        return _normalize_outline(parsed, catalog, answer)
    except Exception as exc:
        logger.exception("presentation outline failed: %s", exc)
        return _normalize_outline(_fallback_outline(answer, catalog), catalog, answer)


def fill_slide(
    *,
    outline: dict[str, Any],
    slide_index: int,
    answer: str,
    charts: list[dict[str, Any]] | None = None,
    dashboards: list[dict[str, Any]] | None = None,
    history: list[dict[str, str]] | None = None,
    filled_slides: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    catalog = _catalog(charts, dashboards)
    known = {str(c.get("chart_id")) for c in (catalog.get("charts") or [])}
    outline_slides = outline.get("slides") or []
    if slide_index < 0 or slide_index >= len(outline_slides):
        raise ValueError("slide_index out of range")
    outline_slide = outline_slides[slide_index]
    payload = {
        "deck_title": outline.get("deck_title"),
        "slide_index": slide_index,
        "slides_total": len(outline_slides),
        "current_slide": outline_slide,
        "outline": [
            {
                "index": i,
                "layout": s.get("layout"),
                "title": s.get("title"),
                "goal": s.get("goal"),
                "chart_ids": s.get("chart_ids") or [],
            }
            for i, s in enumerate(outline_slides)
        ],
        "already_filled_slides": (filled_slides or [])[-8:],
        "answer": (answer or "")[:12000],
        "history": _history_brief(history),
        "catalog": catalog,
    }
    messages = [
        {"role": "system", "content": _SLIDE_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    try:
        raw = chat_messages(messages, think=False)
        parsed = _extract_json_object(raw) or {}
        if not isinstance(parsed, dict):
            return _fallback_fill_slide(outline_slide, answer, known)
        return _normalize_slide(parsed, outline_slide=outline_slide, known=known)
    except Exception as exc:
        logger.exception("presentation slide fill failed idx=%s: %s", slide_index, exc)
        return _fallback_fill_slide(outline_slide, answer, known)


def design_presentation(
    *,
    answer: str,
    charts: list[dict[str, Any]] | None = None,
    dashboards: list[dict[str, Any]] | None = None,
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Полный пайплайн: каркас → заполнение каждого слайда."""
    outline = design_outline(
        answer=answer,
        charts=charts,
        dashboards=dashboards,
        history=history,
    )
    filled: list[dict[str, Any]] = []
    for idx in range(len(outline.get("slides") or [])):
        slide = fill_slide(
            outline=outline,
            slide_index=idx,
            answer=answer,
            charts=charts,
            dashboards=dashboards,
            history=history,
            filled_slides=filled,
        )
        filled.append(slide)
    return {
        "deck_title": outline.get("deck_title") or "Презентация",
        "slides": filled,
    }


def iter_design_presentation(
    *,
    answer: str,
    charts: list[dict[str, Any]] | None = None,
    dashboards: list[dict[str, Any]] | None = None,
    history: list[dict[str, str]] | None = None,
) -> Iterator[dict[str, Any]]:
    """SSE-пайплайн с прогрессом."""
    yield {"type": "status", "label": "Собираю структуру…"}
    outline = design_outline(
        answer=answer,
        charts=charts,
        dashboards=dashboards,
        history=history,
    )
    yield {
        "type": "outline",
        "deck_title": outline.get("deck_title"),
        "slides_count": len(outline.get("slides") or []),
        "outline": outline,
    }

    filled: list[dict[str, Any]] = []
    total = len(outline.get("slides") or [])
    for idx in range(total):
        yield {
            "type": "status",
            "label": f"Пишу слайд {idx + 1} из {total}…",
            "index": idx,
            "total": total,
        }
        slide = fill_slide(
            outline=outline,
            slide_index=idx,
            answer=answer,
            charts=charts,
            dashboards=dashboards,
            history=history,
            filled_slides=filled,
        )
        filled.append(slide)
        yield {"type": "slide", "index": idx, "total": total, "slide": slide}

    deck = {"deck_title": outline.get("deck_title") or "Презентация", "slides": filled}
    yield {"type": "done", "deck": deck}
