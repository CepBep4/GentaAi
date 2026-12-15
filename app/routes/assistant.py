from __future__ import annotations

import json
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from ..agent.loop import iter_agent, run_agent
from ..agent.pdf_deck import filename_from_title, render_deck_pdf
from ..agent.presentation import design_presentation, iter_design_presentation
from ..chats import store

router = APIRouter(prefix="/api/assistant", tags=["assistant"])


class CreateChatBody(BaseModel):
    title: str = "Новый чат"


class MessageBody(BaseModel):
    content: str = Field(min_length=1)
    history: list[dict[str, str]] | None = None


class AskBody(BaseModel):
    message: str = Field(min_length=1)
    history: list[dict[str, str]] | None = None
    chat_id: str | None = None
    advanced: bool = False
    declined_advanced: bool = False
    research: bool = False
    declined_research: bool = False


class PresentationBody(BaseModel):
    answer: str = Field(min_length=1)
    charts: list[dict[str, Any]] | None = None
    dashboards: list[dict[str, Any]] | None = None
    history: list[dict[str, str]] | None = None


class SaveChatBody(BaseModel):
    title: str | None = None
    messages: list[dict[str, Any]] | None = None
    token_usage: dict[str, Any] | None = None


class PresentationPdfBody(BaseModel):
    deck: dict[str, Any]
    charts: list[dict[str, Any]] | None = None
    dashboards: list[dict[str, Any]] | None = None


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def _resolve_history(
    *,
    chat: dict[str, Any] | None,
    history: list[dict[str, str]] | None,
) -> list[dict[str, str]]:
    if history is not None:
        return history
    current = chat or {}
    return [
        {"role": str(m.get("role")), "content": str(m.get("content") or m.get("text") or "")}
        for m in (current.get("messages") or [])
        if m.get("role") in {"user", "assistant"} and (m.get("content") or m.get("text"))
    ]


@router.get("/chats")
def list_chats() -> dict[str, Any]:
    return {"chats": store.list()}


@router.post("/chats")
def create_chat(body: CreateChatBody | None = None) -> dict[str, Any]:
    title = (body.title if body else None) or "Новый чат"
    return {"chat": store.create(title=title)}


@router.get("/chats/{chat_id}")
def get_chat(chat_id: str) -> dict[str, Any]:
    chat = store.get(chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Чат не найден")
    return {"chat": chat}


@router.put("/chats/{chat_id}")
def save_chat(chat_id: str, body: SaveChatBody) -> dict[str, Any]:
    chat = store.save_snapshot(
        chat_id,
        title=body.title,
        messages=body.messages,
        token_usage=body.token_usage,
    )
    if not chat:
        raise HTTPException(status_code=404, detail="Чат не найден")
    return {"chat": chat}


@router.delete("/chats/{chat_id}")
def delete_chat(chat_id: str) -> dict[str, Any]:
    ok = store.delete(chat_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Чат не найден")
    return {"ok": True}


@router.post("/chats/{chat_id}/clear")
def clear_chat(chat_id: str) -> dict[str, Any]:
    chat = store.clear_messages(chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Чат не найден")
    return {"chat": chat}


@router.post("/chats/{chat_id}/messages")
def post_message(chat_id: str, body: MessageBody) -> dict[str, Any]:
    chat = store.get(chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Чат не найден")

    history = _resolve_history(chat=chat, history=body.history)

    try:
        result = run_agent(user_message=body.content, history=history, chat_id=chat_id)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Агент недоступен: {exc}") from exc

    updated = store.append_messages(
        chat_id,
        user_text=body.content,
        assistant_text=result["answer"],
        steps=result.get("steps") or [],
    )
    return {
        "chat": updated,
        "answer": result["answer"],
        "steps": result.get("steps") or [],
        "steps_count": result.get("steps_count") or 0,
    }


@router.post("/ask")
def ask(body: AskBody) -> dict[str, Any]:
    chat_id = body.chat_id
    if chat_id:
        chat = store.get(chat_id)
        if not chat:
            raise HTTPException(status_code=404, detail="Чат не найден")
    else:
        chat = store.create()
        chat_id = chat["id"]

    history = _resolve_history(chat=store.get(chat_id), history=body.history)

    try:
        result = run_agent(
            user_message=body.message,
            history=history,
            advanced=bool(body.advanced),
            declined_advanced=bool(body.declined_advanced),
            research=bool(body.research),
            declined_research=bool(body.declined_research),
            chat_id=chat_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Агент недоступен: {exc}") from exc

    updated = store.append_messages(
        chat_id,
        user_text=body.message,
        assistant_text=result["answer"],
        steps=result.get("steps") or [],
    )
    return {
        "chat_id": chat_id,
        "chat": updated,
        "answer": result["answer"],
        "steps": result.get("steps") or [],
        "steps_count": result.get("steps_count") or 0,
        "advanced": bool(result.get("advanced")),
        "research": bool(result.get("research")),
        "dialogs": result.get("dialogs") or [],
        "charts": result.get("charts") or [],
    }


@router.post("/presentation")
def build_presentation_plan(body: PresentationBody) -> dict[str, Any]:
    try:
        deck = design_presentation(
            answer=body.answer,
            charts=body.charts or [],
            dashboards=body.dashboards or [],
            history=body.history or [],
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Не удалось спроектировать презентацию: {exc}") from exc
    return {"deck": deck}


@router.post("/presentation/stream")
def build_presentation_plan_stream(body: PresentationBody) -> StreamingResponse:
    def event_stream():
        try:
            for event in iter_design_presentation(
                answer=body.answer,
                charts=body.charts or [],
                dashboards=body.dashboards or [],
                history=body.history or [],
            ):
                yield _sse(event)
        except Exception as exc:
            yield _sse({"type": "error", "message": str(exc)})
            yield _sse({"type": "done", "error": True})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/presentation/pdf")
def build_presentation_pdf(body: PresentationPdfBody) -> Response:
    try:
        pdf_bytes = render_deck_pdf(
            body.deck or {},
            charts=body.charts or [],
            dashboards=body.dashboards or [],
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Не удалось собрать PDF: {exc}") from exc

    title = str((body.deck or {}).get("deck_title") or "presentation")
    filename = filename_from_title(title)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}",
            "Cache-Control": "no-store",
        },
    )


@router.post("/ask/stream")
def ask_stream(body: AskBody) -> StreamingResponse:
    chat_id = body.chat_id
    if chat_id:
        chat = store.get(chat_id)
        if not chat:
            raise HTTPException(status_code=404, detail="Чат не найден")
    else:
        chat = store.create()
        chat_id = chat["id"]

    history = _resolve_history(chat=store.get(chat_id), history=body.history)

    def event_stream():
        yield _sse({"type": "meta", "chat_id": chat_id})
        final_answer = ""
        final_steps: list[dict[str, Any]] = []
        failed = False
        try:
            for event in iter_agent(
                user_message=body.message,
                history=history,
                advanced=bool(body.advanced),
                declined_advanced=bool(body.declined_advanced),
                research=bool(body.research),
                declined_research=bool(body.declined_research),
                chat_id=chat_id,
            ):
                if event.get("type") == "final":
                    final_answer = str(event.get("answer") or "")
                    final_steps = list(event.get("steps") or [])
                elif event.get("type") in {"ask_advanced", "ask_research", "ask_user"}:
                    # Не сохраняем final: ждём ответа пользователя в UI.
                    failed = False
                elif event.get("type") == "error":
                    failed = True
                yield _sse(event)
        except Exception as exc:
            failed = True
            yield _sse({"type": "error", "message": str(exc)})
            yield _sse({"type": "done", "error": True})

        if final_answer and not failed:
            store.append_messages(
                chat_id,
                user_text=body.message,
                assistant_text=final_answer,
                steps=final_steps,
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
