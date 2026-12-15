from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from threading import Lock
from typing import Any

_MAX_NOTES = 40
_MAX_NOTE_CHARS = 2000


def _data_path() -> Path:
    root = Path(os.environ.get("GENTA_DATA_DIR") or "/app/data")
    root.mkdir(parents=True, exist_ok=True)
    return root / "assistant_chats.json"


class ChatStore:
    def __init__(self) -> None:
        self._lock = Lock()
        self._chats: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        path = _data_path()
        if not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        chats = raw.get("chats") if isinstance(raw, dict) else None
        if not isinstance(chats, dict):
            return
        for chat_id, chat in chats.items():
            if isinstance(chat, dict) and chat.get("id"):
                chat.setdefault("notes", [])
                chat.setdefault("messages", [])
                self._chats[str(chat_id)] = chat

    def _save_locked(self) -> None:
        path = _data_path()
        payload = {"version": 1, "chats": self._chats}
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    def create(self, title: str = "Новый чат") -> dict[str, Any]:
        chat_id = str(uuid.uuid4())
        now = time.time()
        chat = {
            "id": chat_id,
            "title": title or "Новый чат",
            "messages": [],
            "notes": [],
            "token_usage": {"input_tokens": 0, "output_tokens": 0},
            "created_at": now,
            "updated_at": now,
        }
        with self._lock:
            self._chats[chat_id] = chat
            self._save_locked()
        return dict(chat)

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            items = [dict(chat) for chat in self._chats.values()]
        items.sort(key=lambda row: row.get("updated_at") or 0, reverse=True)
        return items

    def get(self, chat_id: str) -> dict[str, Any] | None:
        with self._lock:
            chat = self._chats.get(chat_id)
            return dict(chat) if chat else None

    def delete(self, chat_id: str) -> bool:
        with self._lock:
            removed = self._chats.pop(chat_id, None) is not None
            if removed:
                self._save_locked()
            return removed

    def clear_messages(self, chat_id: str) -> dict[str, Any] | None:
        with self._lock:
            chat = self._chats.get(chat_id)
            if not chat:
                return None
            chat["messages"] = []
            chat["notes"] = []
            chat["title"] = "Новый чат"
            chat["token_usage"] = {"input_tokens": 0, "output_tokens": 0}
            chat["context_summary"] = ""
            chat["context_compacted_count"] = 0
            chat["updated_at"] = time.time()
            self._save_locked()
            return dict(chat)

    def save_snapshot(
        self,
        chat_id: str,
        *,
        title: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        token_usage: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            chat = self._chats.get(chat_id)
            if not chat:
                return None
            if title is not None and str(title).strip():
                chat["title"] = str(title).strip()[:80]
            if messages is not None:
                chat["messages"] = list(messages)
            if isinstance(token_usage, dict):
                chat["token_usage"] = {
                    "input_tokens": max(0, int(token_usage.get("input_tokens") or 0)),
                    "output_tokens": max(0, int(token_usage.get("output_tokens") or 0)),
                    "context_tokens": max(0, int(token_usage.get("context_tokens") or 0)),
                    "context_limit": max(0, int(token_usage.get("context_limit") or 0)),
                }
            chat["updated_at"] = time.time()
            self._save_locked()
            return dict(chat)

    def set_context_summary(
        self,
        chat_id: str,
        summary: str,
        compacted_count: int,
    ) -> dict[str, Any] | None:
        with self._lock:
            chat = self._chats.get(chat_id)
            if not chat:
                return None
            chat["context_summary"] = str(summary or "").strip()[:12000]
            chat["context_compacted_count"] = max(0, int(compacted_count or 0))
            chat["updated_at"] = time.time()
            self._save_locked()
            return {
                "context_summary": chat["context_summary"],
                "context_compacted_count": chat["context_compacted_count"],
            }

    def notes(self, chat_id: str) -> list[dict[str, Any]]:
        with self._lock:
            chat = self._chats.get(chat_id)
            if not chat:
                return []
            return list(chat.get("notes") or [])

    def upsert_note(self, chat_id: str, title: str, text: str) -> dict[str, Any]:
        title = " ".join(str(title or "").split()).strip()[:80]
        text = str(text or "").strip()[:_MAX_NOTE_CHARS]
        if not title or not text:
            return {"ok": False, "error": "Нужны title и text"}
        with self._lock:
            chat = self._chats.get(chat_id)
            if not chat:
                return {"ok": False, "error": "Чат не найден"}
            notes = list(chat.get("notes") or [])
            key = title.casefold()
            now = time.time()
            found = None
            for note in notes:
                if str(note.get("title") or "").casefold() == key:
                    note["title"] = title
                    note["text"] = text
                    note["updated_at"] = now
                    found = note
                    break
            if found is None:
                if len(notes) >= _MAX_NOTES:
                    notes.sort(key=lambda row: row.get("updated_at") or 0)
                    notes = notes[1:]
                found = {
                    "id": str(uuid.uuid4()),
                    "title": title,
                    "text": text,
                    "updated_at": now,
                }
                notes.append(found)
            chat["notes"] = notes
            chat["updated_at"] = now
            self._save_locked()
            return {"ok": True, "note": dict(found), "notes": list(notes)}

    def delete_note(self, chat_id: str, title: str) -> dict[str, Any]:
        key = " ".join(str(title or "").split()).strip().casefold()
        if not key:
            return {"ok": False, "error": "Нужен title"}
        with self._lock:
            chat = self._chats.get(chat_id)
            if not chat:
                return {"ok": False, "error": "Чат не найден"}
            notes = [
                note
                for note in (chat.get("notes") or [])
                if str(note.get("title") or "").casefold() != key
            ]
            chat["notes"] = notes
            chat["updated_at"] = time.time()
            self._save_locked()
            return {"ok": True, "notes": list(notes)}

    def append_messages(
        self,
        chat_id: str,
        *,
        user_text: str,
        assistant_text: str,
        steps: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            chat = self._chats.get(chat_id)
            if not chat:
                return None
            messages = list(chat.get("messages") or [])
            now = time.time()
            messages.append(
                {"id": str(uuid.uuid4()), "role": "user", "content": user_text, "text": user_text, "at": now}
            )
            messages.append(
                {
                    "id": str(uuid.uuid4()),
                    "role": "assistant",
                    "content": assistant_text,
                    "text": assistant_text,
                    "at": now,
                    "steps": steps or [],
                }
            )
            if chat.get("title") in (None, "", "Новый чат"):
                title = user_text.strip().replace("\n", " ")
                chat["title"] = title[:42] + ("…" if len(title) > 42 else "")
            chat["messages"] = messages
            chat["updated_at"] = now
            self._save_locked()
            return dict(chat)


store = ChatStore()
