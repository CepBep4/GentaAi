from __future__ import annotations

import threading

from ..chats import store

_local = threading.local()


def bind_note_chat(chat_id: str | None) -> None:
    _local.chat_id = chat_id or None


def current_note_chat() -> str | None:
    return getattr(_local, "chat_id", None)


def list_notes() -> dict:
    chat_id = current_note_chat()
    if not chat_id:
        return {"ok": False, "error": "Заметки доступны только внутри чата", "notes": []}
    notes = store.notes(chat_id)
    return {"ok": True, "notes": notes, "count": len(notes)}


def save_note(title: str = "", text: str = "") -> dict:
    chat_id = current_note_chat()
    if not chat_id:
        return {"ok": False, "error": "Заметки доступны только внутри чата"}
    return store.upsert_note(chat_id, title, text)


def delete_note(title: str = "") -> dict:
    chat_id = current_note_chat()
    if not chat_id:
        return {"ok": False, "error": "Заметки доступны только внутри чата"}
    return store.delete_note(chat_id, title)
