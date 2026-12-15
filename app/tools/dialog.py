from __future__ import annotations

import re
from typing import Any

from ..db import connect

_TRACK_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _safe_track_id(value: str) -> str | None:
    tid = str(value or "").strip()
    if not tid or not _TRACK_RE.fullmatch(tid):
        return None
    return tid


def share_dialog(track_id: str) -> dict[str, Any]:
    """Подготовить диалог для прослушивания прямо в чате."""
    tid = _safe_track_id(track_id)
    if not tid:
        return {
            "ok": False,
            "error": "Некорректный track_id. Нужен идентификатор звонка из данных.",
        }

    try:
        with connect() as conn:
            row = conn.execute(
                """
                SELECT
                  c.track_id,
                  c.operator,
                  c.creditor,
                  c.created_at,
                  c.filename,
                  LEFT(COALESCE(c.transcript, ''), 500) AS transcript_preview,
                  m.status_raw
                FROM calls c
                LEFT JOIN mvr_call_metrics m ON m.track_id = c.track_id
                WHERE c.track_id = %s
                LIMIT 1
                """,
                (tid,),
            ).fetchone()
    except Exception as exc:
        return {"ok": False, "error": f"Не удалось найти диалог: {exc}", "track_id": tid}

    if not row:
        return {
            "ok": False,
            "error": f"Диалог с track_id={tid} не найден",
            "track_id": tid,
        }

    created = row.get("created_at")
    created_at = created.isoformat() if hasattr(created, "isoformat") else (str(created) if created else None)
    marker = f"[[dialog:{tid}]]"
    return {
        "ok": True,
        "type": "dialog",
        "track_id": tid,
        "operator": row.get("operator"),
        "creditor": row.get("creditor"),
        "created_at": created_at,
        "filename": row.get("filename"),
        "status_raw": row.get("status_raw"),
        "transcript_preview": row.get("transcript_preview") or "",
        "chat_marker": marker,
        "instruction": (
            "Чтобы пользователь мог прослушать диалог в чате, "
            f"обязательно вставь в final маркер {marker} отдельной строкой."
        ),
    }
