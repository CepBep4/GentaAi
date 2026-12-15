"""Server-side landscape PDF deck renderer (reportlab)."""

from __future__ import annotations

import html as html_lib
import math
import re
from io import BytesIO
from pathlib import Path
from typing import Any

from reportlab.lib.colors import Color, HexColor, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

PAGE_W = 1920.0
PAGE_H = 1080.0
BG = HexColor("#F7F9FC")
INK = HexColor("#152033")
BLUE = HexColor("#0A42AB")
VIOLET = HexColor("#4038C4")
MUTED = HexColor("#64748B")
TRACK = HexColor("#E8EDF3")
RULE = HexColor("#0A42AB")

PALETTE = [
    HexColor("#3B82F6"),
    HexColor("#0EA5E9"),
    HexColor("#22C55E"),
    HexColor("#F59E0B"),
    HexColor("#EF4444"),
    HexColor("#8B5CF6"),
    HexColor("#14B8A6"),
    HexColor("#F97316"),
]

_FONT_NAMES = {"reg": "Helvetica", "bold": "Helvetica-Bold"}
_FONTS_READY = False

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def _font(bold: bool = False) -> str:
    return _FONT_NAMES["bold" if bold else "reg"]


def _register_fonts() -> None:
    global _FONTS_READY
    if _FONTS_READY:
        return
    candidates = [
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/TTF"),
        Path("/usr/share/fonts/truetype/liberation"),
    ]
    regular = bold = None
    for root in candidates:
        r = root / "DejaVuSans.ttf"
        b = root / "DejaVuSans-Bold.ttf"
        if r.exists() and b.exists():
            regular, bold = r, b
            break
        r2 = root / "LiberationSans-Regular.ttf"
        b2 = root / "LiberationSans-Bold.ttf"
        if r2.exists() and b2.exists():
            regular, bold = r2, b2
            break
    if regular and bold:
        pdfmetrics.registerFont(TTFont("DeckSans", str(regular)))
        pdfmetrics.registerFont(TTFont("DeckSans-Bold", str(bold)))
        _FONT_NAMES["reg"] = "DeckSans"
        _FONT_NAMES["bold"] = "DeckSans-Bold"
    _FONTS_READY = True


def _hex(raw: Any, fallback: HexColor) -> HexColor:
    s = str(raw or "").strip()
    if not s:
        return fallback
    if not s.startswith("#"):
        s = f"#{s}"
    try:
        return HexColor(s)
    except Exception:
        return fallback


def _item_color(item: dict[str, Any], index: int) -> HexColor:
    return _hex(item.get("color"), PALETTE[index % len(PALETTE)])


def _strip_html(raw: str) -> str:
    text = html_lib.unescape(_TAG_RE.sub(" ", raw or ""))
    return _WS_RE.sub(" ", text).strip()


def _index_charts(
    charts: list[dict[str, Any]] | None,
    dashboards: list[dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for chart in charts or []:
        cid = str(chart.get("chart_id") or "").strip()
        if cid:
            out[cid] = chart
    for dash in dashboards or []:
        for chart in dash.get("charts") or []:
            cid = str(chart.get("chart_id") or "").strip()
            if cid:
                out[cid] = chart
    return out


def _pick_ids(requested: list[Any] | None, chart_by_id: dict[str, dict[str, Any]], count: int) -> list[str]:
    out: list[str] = []
    for raw in requested or []:
        key = str(raw)
        if key in chart_by_id and key not in out:
            out.append(key)
        if len(out) >= count:
            return out
    for key in chart_by_id:
        if key not in out:
            out.append(key)
        if len(out) >= count:
            break
    return out[:count]


def _wrap(c: canvas.Canvas, text: str, font: str, size: float, max_w: float) -> list[str]:
    words = (text or "").split()
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for word in words[1:]:
        trial = f"{cur} {word}"
        if c.stringWidth(trial, font, size) <= max_w:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    lines.append(cur)
    return lines


def _draw_bg(c: canvas.Canvas) -> None:
    c.setFillColor(BG)
    c.rect(0, 0, PAGE_W, PAGE_H, fill=1, stroke=0)
    c.setFillColor(BLUE)
    c.rect(0, 0, 10, PAGE_H, fill=1, stroke=0)


def _draw_logo(c: canvas.Canvas, right: float, bottom: float) -> None:
    """NAST badge + НЕЙРО/АСТ — same structure as web Logo."""
    scale = 1.35
    badge_w = 54 * scale
    badge_h = 46 * scale
    gap = 10 * scale
    words_w = 78 * scale
    total_w = badge_w + gap + words_w
    x0 = right - total_w
    y0 = bottom

    # Gradient approximation: top blue → bottom violet
    c.setFillColor(BLUE)
    c.roundRect(x0, y0 + badge_h * 0.45, badge_w, badge_h * 0.55, 6 * scale, fill=1, stroke=0)
    c.setFillColor(VIOLET)
    c.roundRect(x0, y0, badge_w, badge_h * 0.55, 6 * scale, fill=1, stroke=0)
    c.setFillColor(HexColor("#1E44B0"))
    c.rect(x0, y0 + badge_h * 0.38, badge_w, badge_h * 0.24, fill=1, stroke=0)

    c.setFillColor(white)
    c.setFont(_font(True), 15 * scale)
    letters = [("N", 0, 1), ("A", 1, 1), ("S", 0, 0), ("T", 1, 0)]
    cell_w = badge_w / 2
    cell_h = badge_h / 2
    for letter, col, row in letters:
        cx = x0 + cell_w * (col + 0.5)
        cy = y0 + cell_h * (row + 0.42)
        c.drawCentredString(cx, cy, letter)

    wx = x0 + badge_w + gap
    c.setFont(_font(True), 16 * scale)
    c.setFillColor(BLUE)
    c.drawString(wx, y0 + badge_h * 0.58, "НЕЙРО")
    c.setFillColor(VIOLET)
    c.drawString(wx, y0 + badge_h * 0.18, "АСТ")


def _draw_footer(c: canvas.Canvas, page: int, total: int) -> None:
    c.setFillColor(MUTED)
    c.setFont(_font(), 14)
    c.drawString(72, 34, f"{page} / {total}")
    _draw_logo(c, PAGE_W - 56, 22)


def _draw_title(c: canvas.Canvas, title: str, x: float, top: float, max_w: float) -> float:
    """Returns y of content start below title + rule."""
    size = 44
    lines = _wrap(c, title or "", _font(True), size, max_w)
    y = top
    c.setFillColor(INK)
    c.setFont(_font(True), size)
    for line in lines[:3]:
        y -= size * 1.15
        c.drawString(x, y, line)
    y -= 14
    c.setFillColor(RULE)
    c.roundRect(x, y, 56, 4, 2, fill=1, stroke=0)
    return y - 28


def _draw_bullets(
    c: canvas.Canvas,
    bullets: list[str],
    x: float,
    top: float,
    max_w: float,
    max_h: float,
    *,
    font_size: float = 26,
) -> None:
    items = [str(b).strip() for b in (bullets or []) if str(b).strip()][:8]
    if not items:
        return
    leading = font_size * 1.38
    gap = 14
    y = top
    bottom = top - max_h
    c.setFont(_font(), font_size)
    for text in items:
        lines = _wrap(c, text, _font(), font_size, max_w - 28)
        block_h = leading * len(lines)
        if y - block_h < bottom:
            break
        c.setFillColor(BLUE)
        c.setFont(_font(True), font_size)
        c.drawString(x, y - font_size * 0.85, "•")
        c.setFillColor(INK)
        c.setFont(_font(), font_size)
        ly = y
        for line in lines:
            ly -= font_size * 0.95
            c.drawString(x + 28, ly, line)
            ly -= font_size * 0.38
        y -= block_h + gap


def _draw_donut(
    c: canvas.Canvas,
    chart: dict[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
) -> None:
    items = list(chart.get("items") or [])
    if not items:
        return
    values = [float(it.get("value") or 0) for it in items]
    total = sum(values) or 1.0
    size = min(h * 0.92, w * 0.42, 520)
    cx = x + size / 2 + 8
    cy = y + h / 2
    r = size / 2 - 4
    chart_type = str(chart.get("chart_type") or "donut").lower()

    angle = 90.0  # start at top, reportlab: 0=east, CCW
    # We want start at top going clockwise → use negative sweeps from 90
    for index, item in enumerate(items):
        sweep = -360.0 * values[index] / total
        color = _item_color(item, index)
        c.setFillColor(color)
        if abs(sweep) >= 359.5:
            c.circle(cx, cy, r, fill=1, stroke=0)
        else:
            c.wedge(cx - r, cy - r, cx + r, cy + r, angle, sweep, fill=1, stroke=0)
        angle += sweep

    if chart_type != "pie":
        hole_r = r * 0.58
        c.setFillColor(BG)
        c.circle(cx, cy, hole_r, fill=1, stroke=0)
        label = str(chart.get("center_label") or int(round(total)))
        c.setFillColor(INK)
        c.setFont(_font(True), max(22, size * 0.11))
        c.drawCentredString(cx, cy - 8, label)

    # Legend
    lx = x + size + 36
    ly = y + h / 2 + min(len(items), 8) * 18
    unit = str(chart.get("unit") or "")
    c.setFont(_font(), 20)
    for index, item in enumerate(items[:10]):
        color = _item_color(item, index)
        c.setFillColor(color)
        c.circle(lx + 5, ly + 4, 5, fill=1, stroke=0)
        c.setFillColor(INK)
        name = str(item.get("label") or "")
        val = f"{item.get('value')}"
        if unit:
            val = f"{val} {unit}"
        name_w = min(280.0, w - size - 160)
        lines = _wrap(c, name, _font(), 20, name_w)
        c.drawString(lx + 18, ly, lines[0] if lines else "")
        c.setFillColor(MUTED)
        c.drawRightString(x + w - 8, ly, val)
        ly -= 34


def _draw_bars(
    c: canvas.Canvas,
    chart: dict[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    horizontal: bool,
) -> None:
    items = list(chart.get("items") or [])[:12]
    if not items:
        return
    values = [float(it.get("value") or 0) for it in items]
    max_v = max(values) or 1.0
    unit = str(chart.get("unit") or "")

    if horizontal:
        row_h = min(42.0, h / max(len(items), 1))
        gap = 10
        label_w = min(200.0, w * 0.28)
        val_w = 70.0
        track_x = x + label_w + 12
        track_w = w - label_w - val_w - 24
        cur_y = y + h - row_h
        for index, item in enumerate(items):
            pct = max(0.04, values[index] / max_v)
            c.setFillColor(INK)
            c.setFont(_font(), 18)
            label = str(item.get("label") or "")
            lines = _wrap(c, label, _font(), 18, label_w)
            c.drawString(x, cur_y + 8, (lines[0] if lines else "")[:40])
            c.setFillColor(TRACK)
            c.roundRect(track_x, cur_y + 6, track_w, 16, 8, fill=1, stroke=0)
            c.setFillColor(_item_color(item, index))
            c.roundRect(track_x, cur_y + 6, track_w * pct, 16, 8, fill=1, stroke=0)
            c.setFillColor(MUTED)
            c.setFont(_font(), 16)
            txt = f"{item.get('value')}"
            if unit:
                txt = f"{txt} {unit}"
            c.drawRightString(x + w, cur_y + 8, txt)
            cur_y -= row_h + gap
            if cur_y < y:
                break
        return

    n = len(items)
    gap = 18
    bar_w = min(64.0, (w - gap * (n + 1)) / max(n, 1))
    chart_h = h - 56
    base = y + 40
    for index, item in enumerate(items):
        pct = max(0.04, values[index] / max_v)
        bh = chart_h * pct
        bx = x + gap + index * (bar_w + gap)
        c.setFillColor(TRACK)
        c.roundRect(bx, base, bar_w, chart_h, 8, fill=1, stroke=0)
        c.setFillColor(_item_color(item, index))
        c.roundRect(bx, base, bar_w, bh, 8, fill=1, stroke=0)
        c.setFillColor(MUTED)
        c.setFont(_font(), 14)
        c.drawCentredString(bx + bar_w / 2, base + bh + 8, str(item.get("value") or ""))
        c.setFillColor(INK)
        c.setFont(_font(), 14)
        label = str(item.get("label") or "")
        lines = _wrap(c, label, _font(), 14, bar_w + gap)
        c.drawCentredString(bx + bar_w / 2, base - 22, (lines[0] if lines else "")[:18])


def _draw_line(
    c: canvas.Canvas,
    chart: dict[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
) -> None:
    items = list(chart.get("items") or [])
    if not items:
        return
    values = [float(it.get("value") or 0) for it in items]
    vmin = min(values)
    vmax = max(values)
    span = (vmax - vmin) or 1.0
    pad_x = 48
    pad_y = 36
    inner_w = w - pad_x * 2
    inner_h = h - pad_y * 2 - 28
    pts = []
    for i, val in enumerate(values):
        px = x + pad_x + (0 if len(values) == 1 else inner_w * i / (len(values) - 1))
        py = y + pad_y + 28 + ((val - vmin) / span) * inner_h
        pts.append((px, py))

    stroke = _hex(chart.get("stroke") or (items[0] or {}).get("color"), PALETTE[0])
    # Axes
    c.setStrokeColor(HexColor("#CBD5E1"))
    c.setLineWidth(1)
    c.line(x + pad_x, y + pad_y + 28, x + pad_x + inner_w, y + pad_y + 28)
    c.line(x + pad_x, y + pad_y + 28, x + pad_x, y + pad_y + 28 + inner_h)

    # Soft area fill (not solid flood)
    if len(pts) >= 2:
        path = c.beginPath()
        path.moveTo(pts[0][0], y + pad_y + 28)
        path.lineTo(pts[0][0], pts[0][1])
        for px, py in pts[1:]:
            path.lineTo(px, py)
        path.lineTo(pts[-1][0], y + pad_y + 28)
        path.close()
        fill = Color(stroke.red, stroke.green, stroke.blue, alpha=0.14)
        c.setFillColor(fill)
        c.drawPath(path, fill=1, stroke=0)

    c.setStrokeColor(stroke)
    c.setLineWidth(3.2)
    c.setLineCap(1)
    c.setLineJoin(1)
    path = c.beginPath()
    path.moveTo(pts[0][0], pts[0][1])
    for px, py in pts[1:]:
        path.lineTo(px, py)
    c.drawPath(path, fill=0, stroke=1)

    for px, py in pts:
        c.setFillColor(stroke)
        c.circle(px, py, 4.5, fill=1, stroke=0)
        c.setFillColor(BG)
        c.circle(px, py, 2.2, fill=1, stroke=0)

    c.setFillColor(MUTED)
    c.setFont(_font(), 13)
    for i, item in enumerate(items):
        label = str(item.get("label") or "")
        if not label:
            continue
        c.drawCentredString(pts[i][0], y + 10, label[:16])


def _draw_chart(c: canvas.Canvas, chart: dict[str, Any] | None, x: float, y: float, w: float, h: float) -> None:
    if not chart:
        c.setFillColor(MUTED)
        c.setFont(_font(), 20)
        c.drawCentredString(x + w / 2, y + h / 2, "График недоступен")
        return
    # Soft panel so chart doesn't look clipped against page edge
    c.setFillColor(white)
    c.setStrokeColor(HexColor("#E2E8F0"))
    c.setLineWidth(1)
    c.roundRect(x, y, w, h, 18, fill=1, stroke=1)
    inner_x, inner_y = x + 24, y + 20
    inner_w, inner_h = w - 48, h - 40
    ctype = str(chart.get("chart_type") or "donut").lower()
    if ctype in {"pie", "donut"}:
        _draw_donut(c, chart, inner_x, inner_y, inner_w, inner_h)
    elif ctype == "hline":
        _draw_bars(c, chart, inner_x, inner_y, inner_w, inner_h, horizontal=True)
    elif ctype in {"line", "curve"}:
        _draw_line(c, chart, inner_x, inner_y, inner_w, inner_h)
    else:
        _draw_bars(c, chart, inner_x, inner_y, inner_w, inner_h, horizontal=False)


def _draw_kpis(c: canvas.Canvas, kpis: list[dict[str, Any]], x: float, top: float, w: float) -> float:
    items = list(kpis or [])[:4]
    if not items:
        return top
    n = len(items)
    gap = 20
    card_w = (w - gap * (n - 1)) / n
    card_h = 150
    y = top - card_h
    tones = {
        "good": (HexColor("#DCFCE7"), HexColor("#166534")),
        "bad": (HexColor("#FEE2E2"), HexColor("#991B1B")),
        "warn": (HexColor("#FFEDD5"), HexColor("#9A3412")),
        "neutral": (HexColor("#EEF2FF"), BLUE),
    }
    for i, kpi in enumerate(items):
        bg, fg = tones.get(str(kpi.get("tone") or "neutral"), tones["neutral"])
        cx = x + i * (card_w + gap)
        c.setFillColor(bg)
        c.roundRect(cx, y, card_w, card_h, 16, fill=1, stroke=0)
        c.setFillColor(fg)
        c.setFont(_font(True), 36)
        c.drawCentredString(cx + card_w / 2, y + 78, str(kpi.get("value") or ""))
        c.setFillColor(INK)
        c.setFont(_font(), 16)
        label = str(kpi.get("label") or "")
        for j, line in enumerate(_wrap(c, label, _font(), 16, card_w - 28)[:2]):
            c.drawCentredString(cx + card_w / 2, y + 36 - j * 20, line)
    return y - 24


def _render_slide(
    c: canvas.Canvas,
    plan: dict[str, Any],
    chart_by_id: dict[str, dict[str, Any]],
    *,
    page: int,
    total: int,
    deck_title: str,
) -> None:
    _draw_bg(c)
    layout = str(plan.get("layout") or "text")
    if layout == "bullets":
        layout = "text"
    if layout == "split":
        layout = "text_chart"

    margin_x = 72
    content_w = PAGE_W - margin_x * 2
    top = PAGE_H - 56
    footer_y = 88  # keep clear of logo/page

    if layout == "title":
        c.setFillColor(RULE)
        c.roundRect(margin_x, PAGE_H / 2 + 70, 64, 5, 2, fill=1, stroke=0)
        c.setFillColor(INK)
        c.setFont(_font(True), 64)
        title = str(plan.get("title") or deck_title or "Аналитический разбор")
        y = PAGE_H / 2 + 40
        for line in _wrap(c, title, _font(True), 64, content_w * 0.92)[:3]:
            c.drawString(margin_x, y, line)
            y -= 74
        sub = str(plan.get("subtitle") or "")
        if sub:
            c.setFillColor(MUTED)
            c.setFont(_font(), 26)
            y -= 8
            for line in _wrap(c, sub, _font(), 26, content_w * 0.85)[:3]:
                c.drawString(margin_x, y, line)
                y -= 34
        _draw_footer(c, page, total)
        return

    if layout in {"closing", "section"}:
        size = 58 if layout == "closing" else 48
        title = str(plan.get("title") or ("Спасибо" if layout == "closing" else ""))
        c.setFillColor(INK)
        c.setFont(_font(True), size)
        y = PAGE_H / 2 + 20
        for line in _wrap(c, title, _font(True), size, content_w * 0.9)[:3]:
            c.drawString(margin_x, y, line)
            y -= size + 12
        sub = str(plan.get("subtitle") or "")
        if sub:
            c.setFillColor(MUTED)
            c.setFont(_font(), 24)
            for line in _wrap(c, sub, _font(), 24, content_w * 0.85)[:3]:
                c.drawString(margin_x, y, line)
                y -= 30
        _draw_footer(c, page, total)
        return

    content_top = _draw_title(c, str(plan.get("title") or ""), margin_x, top, content_w * 0.95)
    avail_h = content_top - footer_y

    need = 2 if layout == "charts" else 1 if layout in {"chart", "text_chart"} else 0
    req = plan.get("chart_ids") or ([plan.get("chart_id")] if plan.get("chart_id") else [])
    ids = _pick_ids(req, chart_by_id, need)

    if layout == "kpi":
        y = _draw_kpis(c, plan.get("kpis") or [], margin_x, content_top, content_w)
        bullets = plan.get("bullets") or []
        if bullets:
            _draw_bullets(c, bullets, margin_x, y, content_w * 0.9, y - footer_y, font_size=22)
        _draw_footer(c, page, total)
        return

    if layout == "html":
        text = _strip_html(str(plan.get("html") or ""))
        bullets = plan.get("bullets") or ([text] if text else [])
        if not bullets and plan.get("subtitle"):
            bullets = [str(plan.get("subtitle"))]
        _draw_bullets(c, bullets, margin_x, content_top, content_w * 0.92, avail_h, font_size=26)
        _draw_footer(c, page, total)
        return

    if layout == "chart":
        if not ids:
            _draw_bullets(
                c,
                plan.get("bullets")
                or [str(plan.get("note") or plan.get("subtitle") or "Нет графика в ответе")],
                margin_x,
                content_top,
                content_w * 0.92,
                avail_h,
                font_size=26,
            )
        else:
            note = str(plan.get("note") or "")
            chart_h = avail_h - (36 if note else 8)
            _draw_chart(c, chart_by_id.get(ids[0]), margin_x, footer_y + (36 if note else 8), content_w, chart_h)
            if note:
                c.setFillColor(MUTED)
                c.setFont(_font(), 16)
                c.drawString(margin_x, footer_y + 10, note[:140])
        _draw_footer(c, page, total)
        return

    if layout == "charts":
        use_ids = ids or _pick_ids([], chart_by_id, 2)
        if not use_ids:
            _draw_bullets(c, ["Графики для слайда не найдены"], margin_x, content_top, content_w, avail_h)
        else:
            gap = 28
            cell_w = (content_w - gap) / min(2, len(use_ids)) if len(use_ids) >= 2 else content_w
            for i, cid in enumerate(use_ids[:2]):
                _draw_chart(
                    c,
                    chart_by_id.get(cid),
                    margin_x + i * (cell_w + gap),
                    footer_y + 8,
                    cell_w,
                    avail_h - 8,
                )
        _draw_footer(c, page, total)
        return

    if layout == "text_chart":
        if ids:
            text_w = content_w * 0.42
            chart_w = content_w * 0.55
            _draw_bullets(
                c,
                plan.get("bullets") or [],
                margin_x,
                content_top,
                text_w - 12,
                avail_h,
                font_size=24,
            )
            _draw_chart(
                c,
                chart_by_id.get(ids[0]),
                margin_x + text_w + 24,
                footer_y + 8,
                chart_w,
                avail_h - 8,
            )
        else:
            _draw_bullets(
                c,
                plan.get("bullets") or [],
                margin_x,
                content_top,
                content_w * 0.92,
                avail_h,
                font_size=26,
            )
        _draw_footer(c, page, total)
        return

    # text default — use space: larger type, wider measure
    _draw_bullets(
        c,
        plan.get("bullets") or [],
        margin_x,
        content_top,
        content_w * 0.88,
        avail_h,
        font_size=28,
    )
    _draw_footer(c, page, total)


def render_deck_pdf(
    deck: dict[str, Any],
    *,
    charts: list[dict[str, Any]] | None = None,
    dashboards: list[dict[str, Any]] | None = None,
) -> bytes:
    _register_fonts()
    chart_by_id = _index_charts(charts, dashboards)
    slides = list(deck.get("slides") or [])
    if not slides:
        raise ValueError("Пустая структура презентации")

    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=(PAGE_W, PAGE_H))
    total = len(slides)
    deck_title = str(deck.get("deck_title") or "Презентация")
    for i, plan in enumerate(slides):
        _render_slide(
            c,
            plan,
            chart_by_id,
            page=i + 1,
            total=total,
            deck_title=deck_title,
        )
        c.showPage()
    c.save()
    return buf.getvalue()


def filename_from_title(title: str) -> str:
    base = re.sub(r"[^a-zA-Zа-яА-Я0-9]+", "-", str(title or "neuro-ast"), flags=re.UNICODE)
    base = base.strip("-").lower()[:48] or "neuro-ast"
    return f"{base}.pdf"
