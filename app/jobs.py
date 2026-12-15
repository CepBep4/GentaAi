from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Any, Iterator

from .agent.loop import iter_agent
from .chats import store

logger = logging.getLogger(__name__)


TERMINAL_STATUSES = frozenset({"done", "cancelled", "error", "waiting"})


class AssistantJobStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._wake = threading.Condition(self._lock)

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return _snapshot(job) if job else None

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return False
            if job.get("status") in TERMINAL_STATUSES:
                return False
            cancel = job.get("_cancel")
            if isinstance(cancel, threading.Event):
                cancel.set()
            job["status"] = "cancelling"
            self._wake.notify_all()
            return True

    def start(
        self,
        *,
        chat_id: str,
        message: str,
        history: list[dict[str, str]] | None,
        advanced: bool,
        declined_advanced: bool,
        research: bool,
        declined_research: bool,
        persist_user_message: bool = True,
    ) -> dict[str, Any]:
        job_id = str(uuid.uuid4())
        cancel = threading.Event()
        now = time.time()
        job: dict[str, Any] = {
            "id": job_id,
            "chat_id": chat_id,
            "status": "running",
            "message": message,
            "events": [{"type": "meta", "chat_id": chat_id, "job_id": job_id}],
            "created_at": now,
            "updated_at": now,
            "result": None,
            "error": None,
            "_cancel": cancel,
        }
        with self._lock:
            self._jobs[job_id] = job
            self._wake.notify_all()

        if persist_user_message:
            store.append_user_message(chat_id, message)
        store.set_active_job(chat_id, job_id)

        thread = threading.Thread(
            target=self._run,
            args=(
                job_id,
                message,
                history,
                advanced,
                declined_advanced,
                research,
                declined_research,
                cancel,
                bool(persist_user_message),
            ),
            daemon=True,
            name=f"assistant-job-{job_id[:8]}",
        )
        thread.start()
        return {"job_id": job_id, "chat_id": chat_id}

    def _append_event(self, job_id: str, event: dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job["events"].append(dict(event))
            job["updated_at"] = time.time()
            self._wake.notify_all()

    def _set_status(self, job_id: str, status: str, **extra: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job["status"] = status
            job["updated_at"] = time.time()
            for key, value in extra.items():
                job[key] = value
            self._wake.notify_all()

    def iter_events(self, job_id: str, *, after: int = 0) -> Iterator[dict[str, Any]]:
        sent = max(0, after)
        while True:
            with self._lock:
                job = self._jobs.get(job_id)
                if not job:
                    return
                events = list(job.get("events") or [])
                status = str(job.get("status") or "")
                self._wake.wait(timeout=1.0 if status not in TERMINAL_STATUSES else 0.05)
            while sent < len(events):
                yield dict(events[sent])
                sent += 1
            if status in TERMINAL_STATUSES:
                return

    def _run(
        self,
        job_id: str,
        message: str,
        history: list[dict[str, str]] | None,
        advanced: bool,
        declined_advanced: bool,
        research: bool,
        declined_research: bool,
        cancel: threading.Event,
        persist_user_message: bool,
    ) -> None:
        chat_id = ""
        with self._lock:
            row = self._jobs.get(job_id)
            if row:
                chat_id = str(row.get("chat_id") or "")

        final_answer = ""
        final_steps: list[dict[str, Any]] = []
        final_dialogs: list[dict[str, Any]] = []
        final_charts: list[dict[str, Any]] = []
        final_dashboards: list[dict[str, Any]] = []
        used_advanced = bool(advanced)
        used_research = bool(research)
        failed = False
        waiting_kind: str | None = None
        waiting_payload: dict[str, Any] | None = None

        def should_cancel() -> bool:
            return cancel.is_set()

        try:
            for event in iter_agent(
                user_message=message,
                history=history,
                advanced=advanced,
                declined_advanced=declined_advanced,
                research=research,
                declined_research=declined_research,
                chat_id=chat_id,
            ):
                if cancel.is_set():
                    self._append_event(job_id, {"type": "cancelled", "message": "Запрос отменён"})
                    store.append_assistant_message(
                        chat_id,
                        content="Запрос отменён.",
                        kind="cancelled",
                    )
                    self._set_status(job_id, "cancelled")
                    store.set_active_job(chat_id, None)
                    return

                etype = event.get("type")
                if etype == "final":
                    final_answer = str(event.get("answer") or "")
                    final_steps = list(event.get("steps") or [])
                    final_dialogs = list(event.get("dialogs") or [])
                    final_charts = list(event.get("charts") or [])
                    final_dashboards = list(event.get("dashboards") or [])
                    used_advanced = bool(event.get("advanced"))
                    used_research = bool(event.get("research"))
                elif etype in {"ask_advanced", "ask_research", "ask_user"}:
                    waiting_kind = etype
                    waiting_payload = dict(event)
                elif etype == "error":
                    failed = True

                self._append_event(job_id, event)

            if cancel.is_set():
                self._append_event(job_id, {"type": "cancelled", "message": "Запрос отменён"})
                store.append_assistant_message(chat_id, content="Запрос отменён.", kind="cancelled")
                self._set_status(job_id, "cancelled")
                store.set_active_job(chat_id, None)
                return

            if waiting_kind and waiting_payload:
                question = str(
                    waiting_payload.get("question")
                    or waiting_payload.get("message")
                    or ""
                ).strip()
                if waiting_kind == "ask_user":
                    store.append_assistant_message(
                        chat_id,
                        content=question or "Уточните, пожалуйста, детали запроса.",
                        kind="ask_user",
                        meta={
                            "options": waiting_payload.get("options") or [],
                            "steps": waiting_payload.get("steps") or [],
                        },
                    )
                elif waiting_kind == "ask_advanced":
                    store.append_assistant_message(
                        chat_id,
                        content=question
                        or "Хотите получить ответ в продвинутом режиме с дополнительной проверкой?",
                        kind="ask_advanced",
                        meta={"source_user_text": message, "steps": waiting_payload.get("steps") or []},
                    )
                else:
                    store.append_assistant_message(
                        chat_id,
                        content=question
                        or "Хотите включить исследовательский режим для более полного разбора?",
                        kind="ask_research",
                        meta={"source_user_text": message, "steps": waiting_payload.get("steps") or []},
                    )
                self._set_status(
                    job_id,
                    "waiting",
                    result={"kind": waiting_kind, "question": question},
                )
                store.set_active_job(chat_id, None)
                self._append_event(job_id, {"type": "done"})
                return

            if final_answer and not failed:
                store.append_assistant_message(
                    chat_id,
                    content=final_answer,
                    steps=final_steps,
                    meta={
                        "dialogs": final_dialogs,
                        "charts": final_charts,
                        "dashboards": final_dashboards,
                        "advanced": used_advanced,
                        "research": used_research,
                    },
                )
                result = {
                    "answer": final_answer,
                    "steps": final_steps,
                    "dialogs": final_dialogs,
                    "charts": final_charts,
                    "dashboards": final_dashboards,
                    "advanced": used_advanced,
                    "research": used_research,
                }
                self._set_status(job_id, "done", result=result)
            elif failed:
                self._set_status(job_id, "error", error="agent_error")
            else:
                self._set_status(job_id, "done", result={"answer": ""})
            store.set_active_job(chat_id, None)
            self._append_event(job_id, {"type": "done"})
        except Exception as exc:
            logger.exception("assistant job failed job_id=%s", job_id)
            self._append_event(job_id, {"type": "error", "message": str(exc)})
            self._append_event(job_id, {"type": "done", "error": True})
            store.append_assistant_message(
                chat_id,
                content=f"Ошибка агента: {exc}",
                kind="error",
            )
            self._set_status(job_id, "error", error=str(exc))
            store.set_active_job(chat_id, None)


def _snapshot(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": job.get("id"),
        "chat_id": job.get("chat_id"),
        "status": job.get("status"),
        "message": job.get("message"),
        "created_at": job.get("created_at"),
        "updated_at": job.get("updated_at"),
        "result": job.get("result"),
        "error": job.get("error"),
        "events_count": len(job.get("events") or []),
    }


jobs = AssistantJobStore()