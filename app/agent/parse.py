from __future__ import annotations

import json
import re
from typing import Any


def _extract_json_object(text: str) -> dict[str, Any] | None:
    raw = (text or "").strip()
    if not raw:
        return None

    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL | re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()

    candidates = [raw]
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        candidates.append(raw[start : end + 1])

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None


def _loose_final(text: str) -> str | None:
    """Extract final even if model emitted invalid multiline JSON."""
    raw = (text or "").strip()
    if not raw:
        return None
    match = re.search(r'"final"\s*:\s*"(.*)"\s*\}\s*$', raw, re.DOTALL)
    if not match:
        match = re.search(r'"final"\s*:\s*"(.*)"\s*\}', raw, re.DOTALL)
    if not match:
        return None
    value = match.group(1)
    return (
        value.replace("\\n", "\n")
        .replace("\\t", "\t")
        .replace('\\"', '"')
        .replace("\\\\", "\\")
        .strip()
    )


def _unwrap_final(value: str) -> str:
    text = (value or "").strip()
    nested = _extract_json_object(text)
    if nested and "final" in nested and nested.get("final") is not None:
        inner = str(nested.get("final") or "").strip()
        if inner and inner != text:
            return _unwrap_final(inner)
    loose = _loose_final(text)
    if loose:
        return loose
    return text


def parse_agent_action(text: str) -> dict[str, Any]:
    data = _extract_json_object(text)
    if not data:
        loose = _loose_final(text or "")
        if loose:
            return {"final": loose}
        cleaned = (text or "").strip()
        if cleaned:
            return {"final": cleaned}
        return {"error": "empty_model_output"}

    status = data.get("status") or data.get("label") or data.get("thought")
    status_text = str(status).strip() if status is not None else ""

    ask_advanced = data.get("ask_advanced")
    if ask_advanced is True or str(ask_advanced).strip().lower() in {"1", "true", "yes"}:
        question = (
            data.get("question")
            or data.get("prompt")
            or data.get("message")
            or "Хотите получить ответ в продвинутом режиме с дополнительной проверкой?"
        )
        payload = {
            "ask_advanced": True,
            "question": str(question).strip()
            or "Хотите получить ответ в продвинутом режиме с дополнительной проверкой?",
        }
        if status_text:
            payload["status"] = status_text
        return payload

    ask_research = data.get("ask_research")
    if ask_research is True or str(ask_research).strip().lower() in {"1", "true", "yes"}:
        question = (
            data.get("question")
            or data.get("prompt")
            or data.get("message")
            or "Хотите включить исследовательский режим для более полного разбора?"
        )
        payload = {
            "ask_research": True,
            "question": str(question).strip()
            or "Хотите включить исследовательский режим для более полного разбора?",
        }
        if status_text:
            payload["status"] = status_text
        return payload

    ask_user = data.get("ask_user")
    if ask_user is True or str(ask_user).strip().lower() in {"1", "true", "yes"}:
        question = (
            data.get("question")
            or data.get("prompt")
            or data.get("message")
            or "Уточните, пожалуйста, что именно нужно проверить?"
        )
        options_raw = data.get("options") or data.get("choices") or []
        options: list[str] = []
        if isinstance(options_raw, list):
            for item in options_raw:
                text = str(item or "").strip()
                if text and text not in options:
                    options.append(text)
        payload = {
            "ask_user": True,
            "question": str(question).strip()
            or "Уточните, пожалуйста, что именно нужно проверить?",
        }
        if options:
            payload["options"] = options[:6]
        if status_text:
            payload["status"] = status_text
        return payload

    if "final" in data and data.get("final") is not None:
        payload = {"final": _unwrap_final(str(data.get("final") or ""))}
        if status_text:
            payload["status"] = status_text
        return payload

    plan_raw = data.get("plan") or data.get("tasks") or data.get("agenda")
    if isinstance(plan_raw, list) and plan_raw:
        tasks: list[dict[str, Any]] = []
        for idx, item in enumerate(plan_raw):
            if isinstance(item, str):
                title = item.strip()
                if not title:
                    continue
                tasks.append(
                    {
                        "id": f"t{idx + 1}",
                        "title": title[:120],
                        "goal": title[:240],
                    }
                )
                continue
            if not isinstance(item, dict):
                continue
            title = str(
                item.get("title") or item.get("name") or item.get("task") or ""
            ).strip()
            goal = str(
                item.get("goal") or item.get("why") or item.get("focus") or title
            ).strip()
            if not title and not goal:
                continue
            tid = str(item.get("id") or f"t{idx + 1}").strip() or f"t{idx + 1}"
            tasks.append(
                {
                    "id": tid[:32],
                    "title": (title or goal)[:120],
                    "goal": (goal or title)[:240],
                }
            )
        if tasks:
            payload: dict[str, Any] = {"plan": tasks}
            if status_text:
                payload["status"] = status_text
            return payload

    if ("task_done" in data or "done_task" in data or data.get("findings") is not None) and not data.get(
        "tool"
    ):
        findings = str(data.get("findings") or data.get("result") or data.get("summary") or "").strip()
        markers_raw = data.get("markers") or data.get("chat_markers") or []
        markers: list[str] = []
        if isinstance(markers_raw, list):
            for item in markers_raw:
                text = str(item or "").strip()
                if text and text not in markers:
                    markers.append(text)
        elif isinstance(markers_raw, str) and markers_raw.strip():
            markers.append(markers_raw.strip())
        payload = {
            "task_done": str(
                data.get("task_done") or data.get("done_task") or data.get("id") or ""
            ).strip(),
            "findings": findings,
        }
        if markers:
            payload["markers"] = markers
        if status_text:
            payload["status"] = status_text
        return payload

    if data.get("accept") is True or str(data.get("accept") or "").strip().lower() in {"1", "true", "yes"}:
        payload = {"accept": True, "note": str(data.get("note") or data.get("comment") or "").strip()}
        if status_text:
            payload["status"] = status_text
        return payload

    if data.get("reject") is True or data.get("hint") or data.get("search"):
        hint = str(data.get("hint") or data.get("search") or data.get("comment") or "").strip()
        payload = {"reject": True, "hint": hint}
        if status_text:
            payload["status"] = status_text
        return payload

    if "tool" in data and not str(data.get("tool") or "").strip():
        return {"error": "empty_tool", "status": status_text}

    tool = data.get("tool") or data.get("action") or data.get("name")
    if tool:
        args = data.get("args") or data.get("arguments") or data.get("input") or {}
        if not isinstance(args, dict):
            args = {"query": str(args)}
        payload = {"tool": str(tool).strip(), "args": args}
        if status_text:
            payload["status"] = status_text
        return payload

    if "query" in data:
        payload = {"tool": "run_sql", "args": {"query": str(data.get("query") or "")}}
        if status_text:
            payload["status"] = status_text
        return payload

    loose = _loose_final(json.dumps(data, ensure_ascii=False))
    if loose:
        return {"final": loose}
    return {"final": _unwrap_final(json.dumps(data, ensure_ascii=False))}
