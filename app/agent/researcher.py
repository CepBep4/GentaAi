from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Iterator
from typing import Any

from ..config_loader import load_config
from ..llm.ollama import chat_messages
from ..tools.registry import TOOL_SPECS, run_tool
from ..tools.sql import dumps_tool_result, observe_sql
from .parse import parse_agent_action
from .prompts import agent_datetime_context
from .supervisor import iter_supervisor

logger = logging.getLogger("genta.researcher")

_MARKER_RE = re.compile(r"\[\[(?:dialog|chart|dashboard):[A-Za-z0-9._-]+\]\]")

PLAN_SYSTEM = """Ты планировщик исследования NAST.
Составь каркас будущего отчёта: список разделов/задач. Текст отчёта потом соберётся
подстановкой результатов в этот каркас — сам отчёт моделью целиком писать не нужно.

Правила:
1) Верни РОВНО один JSON без markdown:
   {"status":"Составляю каркас отчёта","plan":[{"id":"t1","title":"...","goal":"..."}, ...]}
2) Наметь столько разделов, сколько нужно для полного ответа — без лимита сверху.
   Каждый пункт плана = раздел отчёта (период, сравнение, статусы, операторы/кредиторы,
   конверсия, аномалии, примеры, визуализация и т.п.).
   Хотя бы один раздел должен быть про визуализацию (графики/дашборд), если есть числа.
3) title — заголовок раздела (3–7 слов). goal — что добрать данными в этот раздел.
4) Не вызывай tools. Не пиши final. Не упоминай SQL/таблицы в title.
5) Не предлагай ask_*.
"""

TASK_SYSTEM = """Ты агент-исследователь NAST. Заполняешь ОДИН раздел каркаса отчёта.
Опирайся только на факты из tools. Не выдумывай числа.

На каждом шаге РОВНО один JSON без markdown:
{"status":"Ищу сравнение с прошлым месяцем","tool":"run_sql","args":{"query":"SELECT ..."}}
или когда раздел готов:
{"status":"Заполняю раздел","task_done":"t1","findings":"Готовый текст раздела...","markers":["[[chart:ID]]"]}

Правила:
1) Делай только то, что нужно для текущего раздела.
   Если раздел про звонок или диалог — сначала analyze_dialogs и не подменяй один слой данных другим.
   Период звонка только по calls.created_at. Пустой call_date — не вывод «диалогов нет».
2) findings — готовый текст ЭТОГО раздела отчёта: 3–8 тезисов/абзацев с цифрами.
   Пиши сразу в том виде, как он пойдёт пользователю. Не одно предложение.
   Без SQL, имён таблиц/колонок, tools, JSON.
3) Графики и медиа обязательны, когда раздел про доли/сравнения/динамику/примеры:
   вызывай share_chart / share_dashboard / share_dialog и вставляй маркеры
   [[chart:ID]] / [[dashboard:ID]] / [[dialog:ID]] в findings отдельными строками.
   Не заменяй графики ASCII и не «описывай картинку словами вместо маркера».
4) Оформление — безопасный HTML (не markdown ### / | таблицы |):
   <h3>, <p>, <table><thead>…</thead><tbody>…</tbody></table>,
   <span class="assistant-hl assistant-hl--good|bad|warn">...</span>,
   <div class="assistant-callout">...</div>, <div class="assistant-kpi-row">...</div>.
5) Не пиши весь отчёт целиком. Не предлагай ask_*.
6) status — от первого лица, просто, без техтерминов.
"""


def _tools_catalog() -> str:
    return json.dumps(TOOL_SPECS, ensure_ascii=False, indent=2)


def _compress_steps(steps: list[dict[str, Any]], *, limit: int = 16) -> str:
    chunks: list[str] = []
    for item in steps[-limit:]:
        tool = item.get("tool")
        if not tool:
            continue
        preview = str(item.get("result_preview") or "")[:3000]
        args = item.get("args") or {}
        chunks.append(
            json.dumps(
                {"tool": tool, "args": args, "result_preview": preview},
                ensure_ascii=False,
            )
        )
    if not chunks:
        return "Лог tools пуст."
    return "\n".join(chunks)


def _status(label: str, *, step: int | None = None, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": "status",
        "status": "researching",
        "label": label,
        "ts": int(time.time() * 1000),
        "researcher": True,
    }
    if step is not None:
        payload["step"] = step
    payload.update(extra)
    return payload


def _default_plan(user_message: str) -> list[dict[str, str]]:
    base = (user_message or "").strip()[:80] or "запросу"
    return [
        {
            "id": "t1",
            "title": "Ключевые цифры по запросу",
            "goal": f"Собрать основные метрики и объёмы по теме: {base}",
        },
        {
            "id": "t2",
            "title": "Сравнение периодов",
            "goal": "Сравнить текущий период с предыдущим и показать динамику",
        },
        {
            "id": "t3",
            "title": "Разрезы и структура",
            "goal": "Разложить по статусам / кредиторам / операторам, где уместно",
        },
        {
            "id": "t4",
            "title": "Аномалии и риски",
            "goal": "Найти выбросы, просадки и вероятные причины",
        },
        {
            "id": "t5",
            "title": "Визуализация и примеры",
            "goal": "Подготовить графики и при необходимости примеры звонков",
        },
    ]


def _normalize_plan(raw: list[dict[str, Any]] | None, user_message: str) -> list[dict[str, str]]:
    tasks: list[dict[str, str]] = []
    for idx, item in enumerate(raw or []):
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        goal = str(item.get("goal") or title).strip()
        if not title:
            continue
        tid = str(item.get("id") or f"t{idx + 1}").strip() or f"t{idx + 1}"
        tasks.append({"id": tid[:32], "title": title[:120], "goal": goal[:240]})
    if len(tasks) < 3:
        return _default_plan(user_message)
    return tasks


def _collect_markers(*texts: str, extra: list[str] | None = None) -> list[str]:
    found: list[str] = []
    for text in texts:
        for match in _MARKER_RE.findall(str(text or "")):
            if match not in found:
                found.append(match)
    for item in extra or []:
        value = str(item or "").strip()
        if value and value not in found:
            found.append(value)
    return found


def _yield_media(tool_name: str, result: dict[str, Any]) -> Iterator[dict[str, Any]]:
    if tool_name == "share_dialog" and result.get("ok"):
        yield {
            "type": "dialog",
            "track_id": result.get("track_id"),
            "dialog": {
                "track_id": result.get("track_id"),
                "operator": result.get("operator"),
                "creditor": result.get("creditor"),
                "created_at": result.get("created_at"),
                "status_raw": result.get("status_raw"),
            },
            "researcher": True,
            "ts": int(time.time() * 1000),
        }
    if tool_name == "share_chart" and result.get("ok"):
        chart = result.get("chart") if isinstance(result.get("chart"), dict) else None
        if chart:
            yield {
                "type": "chart",
                "chart_id": chart.get("chart_id") or result.get("chart_id"),
                "chart": chart,
                "researcher": True,
                "ts": int(time.time() * 1000),
            }
    if tool_name == "share_dashboard" and result.get("ok"):
        dashboard = result.get("dashboard") if isinstance(result.get("dashboard"), dict) else None
        if dashboard:
            yield {
                "type": "dashboard",
                "dashboard_id": dashboard.get("dashboard_id") or result.get("dashboard_id"),
                "dashboard": dashboard,
                "researcher": True,
                "ts": int(time.time() * 1000),
            }
            for chart in dashboard.get("charts") or []:
                if isinstance(chart, dict) and chart.get("chart_id"):
                    yield {
                        "type": "chart",
                        "chart_id": chart.get("chart_id"),
                        "chart": chart,
                        "researcher": True,
                        "ts": int(time.time() * 1000),
                    }


def _make_plan(
    *,
    user_message: str,
    draft: str,
    steps: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    messages: list[dict[str, str]] = [
        {"role": "system", "content": f"{agent_datetime_context()}\n\n{PLAN_SYSTEM}"},
        {
            "role": "user",
            "content": (
                f"Вопрос пользователя:\n{user_message.strip()}\n\n"
                f"Черновик аналитика:\n{draft.strip()}\n\n"
                f"Лог tools:\n{_compress_steps(steps)}\n\n"
                "Составь каркас разделов будущего отчёта (план задач)."
            ),
        },
    ]
    plan_steps: list[dict[str, Any]] = []
    for attempt in range(1, 4):
        raw = chat_messages(messages)
        action = parse_agent_action(raw)
        plan_steps.append(
            {
                "step": attempt,
                "phase": "plan",
                "raw": (raw or "")[:2000],
                "researcher": True,
            }
        )
        if isinstance(action.get("plan"), list) and action["plan"]:
            return _normalize_plan(action["plan"], user_message), plan_steps
        messages.append({"role": "assistant", "content": raw or ""})
        messages.append(
            {
                "role": "user",
                "content": (
                    'Нужен план вида {"plan":[{"id":"t1","title":"...","goal":"..."}, ...]} '
                    "без tools и без final."
                ),
            }
        )
    return _default_plan(user_message), plan_steps


def _run_task(
    *,
    task: dict[str, str],
    task_index: int,
    tasks_total: int,
    user_message: str,
    draft: str,
    prior_findings: list[dict[str, str]],
    max_steps: int,
) -> Iterator[dict[str, Any]]:
    prior = "\n".join(
        f"- {item['title']}: {item['findings'][:500]}"
        for item in prior_findings[-4:]
        if item.get("findings")
    ) or "Пока пусто."
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                f"{agent_datetime_context()}\n\n{TASK_SYSTEM}\n\n"
                f"Доступные tools:\n{_tools_catalog()}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Вопрос пользователя:\n{user_message.strip()}\n\n"
                f"Черновик аналитика (контекст):\n{draft.strip()[:4000]}\n\n"
                f"Уже собранные тезисы:\n{prior}\n\n"
                f"Текущая задача {task_index}/{tasks_total}:\n"
                f"id={task['id']}\ntitle={task['title']}\ngoal={task['goal']}\n\n"
                "Заполни этот раздел каркаса: собери факты tools и верни task_done + findings "
                "(готовый текст раздела, не весь отчёт). "
                "Если есть доли/сравнения — сделай share_chart или share_dashboard и вставь маркеры."
            ),
        },
    ]

    tools_used = 0
    sql_state: dict[str, str] = {"block": "", "query": "", "note": ""}
    findings = ""
    markers: list[str] = []
    task_steps: list[dict[str, Any]] = []

    for step_idx in range(1, max_steps + 1):
        yield _status(
            f"Задача {task_index}/{tasks_total}: {task['title']}",
            step=step_idx,
            task_id=task["id"],
        )
        raw = chat_messages(messages)
        action = parse_agent_action(raw)
        logger.info(
            "researcher task=%s step=%s keys=%s tools=%s",
            task["id"],
            step_idx,
            list(action.keys()),
            tools_used,
        )

        if action.get("ask_advanced") or action.get("ask_user") or action.get("ask_research"):
            messages.append({"role": "assistant", "content": raw or ""})
            messages.append(
                {
                    "role": "user",
                    "content": 'Только tool или {"task_done":"%s","findings":"..."}.' % task["id"],
                }
            )
            continue

        if action.get("plan"):
            messages.append({"role": "assistant", "content": raw or ""})
            messages.append(
                {
                    "role": "user",
                    "content": "План уже есть. Выполняй текущую задачу tool/task_done.",
                }
            )
            continue

        if "final" in action:
            if sql_state.get("block") and step_idx < max_steps:
                messages.append({"role": "assistant", "content": raw or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": sql_state.get("note")
                        or "Запрос к базе ещё не разобран. Исправь его и вызови run_sql снова.",
                    }
                )
                continue
            # Модель рано схлопнула весь отчёт — превратим в findings текущей задачи.
            candidate = str(action.get("final") or "").strip()
            if candidate and (tools_used >= 1 or step_idx >= max_steps):
                findings = candidate
                markers = _collect_markers(candidate)
                task_steps.append(
                    {
                        "step": step_idx,
                        "phase": "task",
                        "task_id": task["id"],
                        "final_as_findings": True,
                        "findings": findings[:4000],
                        "researcher": True,
                    }
                )
                break
            messages.append({"role": "assistant", "content": raw or ""})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Сейчас не общий final. Сначала tool по задаче, затем "
                        f'{{"task_done":"{task["id"]}","findings":"тезисы"}}.'
                    ),
                }
            )
            continue

        if "task_done" in action or action.get("findings") is not None:
            if sql_state.get("block") and step_idx < max_steps:
                messages.append({"role": "assistant", "content": raw or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": sql_state.get("note")
                        or "Запрос к базе ещё не разобран. Исправь его и вызови run_sql снова.",
                    }
                )
                continue
            if tools_used < 1 and step_idx < max_steps:
                messages.append({"role": "assistant", "content": raw or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Сначала сделай хотя бы один tool по этой задаче, "
                            "потом task_done с findings."
                        ),
                    }
                )
                task_steps.append(
                    {
                        "step": step_idx,
                        "phase": "task",
                        "task_id": task["id"],
                        "rejected_task_done": True,
                        "researcher": True,
                    }
                )
                continue
            findings = str(action.get("findings") or "").strip()
            if not findings:
                messages.append({"role": "assistant", "content": raw or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f'findings пустые. Верни {{"task_done":"{task["id"]}",'
                            '"findings":"тезисы с цифрами"}.'
                        ),
                    }
                )
                continue
            if len(findings) < 180 and step_idx < max_steps:
                messages.append({"role": "assistant", "content": raw or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"findings слишком короткие ({len(findings)} символов). "
                            "Разверни в 3–6 тезисов с цифрами и сравнениями, затем снова "
                            f'{{"task_done":"{task["id"]}","findings":"..."}}.'
                        ),
                    }
                )
                task_steps.append(
                    {
                        "step": step_idx,
                        "phase": "task",
                        "task_id": task["id"],
                        "rejected_task_done": True,
                        "reason": "short_findings",
                        "researcher": True,
                    }
                )
                continue
            markers = _collect_markers(findings, extra=action.get("markers") or [])
            task_steps.append(
                {
                    "step": step_idx,
                    "phase": "task",
                    "task_id": task["id"],
                    "findings": findings[:8000],
                    "markers": markers,
                    "tools_used": tools_used,
                    "researcher": True,
                }
            )
            break

        tool_name = str(action.get("tool") or "")
        if not tool_name:
            messages.append({"role": "assistant", "content": raw or ""})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f'Нужен JSON tool или {{"task_done":"{task["id"]}",'
                        '"findings":"тезисы"}.'
                    ),
                }
            )
            continue

        tool_args = action.get("args") if isinstance(action.get("args"), dict) else {}
        label = str(action.get("status") or "").strip() or (
            f"Задача {task_index}/{tasks_total}: {task['title']}"
        )
        yield {
            "type": "tool_start",
            "status": "tool",
            "label": label,
            "tool": tool_name,
            "args": tool_args,
            "step": step_idx,
            "task_id": task["id"],
            "researcher": True,
            "ts": int(time.time() * 1000),
        }
        result = run_tool(tool_name, tool_args)
        result_text = dumps_tool_result(result)
        ok = not (isinstance(result, dict) and result.get("ok") is False) and not (
            isinstance(result, dict) and result.get("error")
        )
        tools_used += 1
        yield from _yield_media(tool_name, result if isinstance(result, dict) else {})
        yield {
            "type": "tool_done",
            "status": "analyzing",
            "label": f"Разбираю задачу {task_index}/{tasks_total}",
            "tool": tool_name,
            "ok": ok,
            "step": step_idx,
            "task_id": task["id"],
            "researcher": True,
            "ts": int(time.time() * 1000),
        }
        task_steps.append(
            {
                "step": step_idx,
                "phase": "task",
                "task_id": task["id"],
                "tool": tool_name,
                "args": tool_args,
                "result_preview": result_text[:5000],
                "raw": (raw or "")[:2000],
                "researcher": True,
            }
        )
        messages.append({"role": "assistant", "content": json.dumps(action, ensure_ascii=False)})
        sql_note = observe_sql(sql_state, tool_name, tool_args, result if isinstance(result, dict) else {})
        if sql_note:
            followup = f"Результат tool `{tool_name}`:\n{result_text}\n\n{sql_note}"
        else:
            followup = (
                f"Результат tool `{tool_name}`:\n{result_text}\n\n"
                "Если фактов ещё мало — следующий tool. Иначе верни "
                f'{{"task_done":"{task["id"]}","findings":"плотные тезисы с цифрами"}}.'
            )
        if tool_name in {"share_dialog", "share_chart", "share_dashboard"} and isinstance(
            result, dict
        ) and result.get("ok"):
            followup += (
                f"\nМаркер для findings/markers: {result.get('chat_marker')}"
            )
        messages.append({"role": "user", "content": followup})
    else:
        # Force close task from accumulated tool previews.
        messages.append(
            {
                "role": "user",
                "content": (
                    f'Лимит шагов задачи. Верни {{"task_done":"{task["id"]}",'
                    '"findings":"лучшее, что удалось подтвердить по этой задаче"}.'
                ),
            }
        )
        raw = chat_messages(messages)
        action = parse_agent_action(raw)
        findings = str(action.get("findings") or action.get("final") or "").strip()
        markers = _collect_markers(findings, extra=action.get("markers") or [])
        if not findings:
            findings = (
                f"По задаче «{task['title']}» не удалось собрать устойчивые тезисы "
                "в лимит шагов."
            )
        task_steps.append(
            {
                "step": max_steps + 1,
                "phase": "task",
                "task_id": task["id"],
                "forced": True,
                "findings": findings[:4000],
                "markers": markers,
                "tools_used": tools_used,
                "raw": (raw or "")[:2000],
                "researcher": True,
            }
        )

    yield {
        "type": "research_task_done",
        "task": task,
        "findings": findings,
        "markers": markers,
        "tools_used": tools_used,
        "steps": task_steps,
        "researcher": True,
        "ts": int(time.time() * 1000),
    }


def _first_bullets(text: str, *, limit: int = 2) -> list[str]:
    bullets: list[str] = []
    for line in (text or "").splitlines():
        cleaned = line.strip().lstrip("-*•").strip()
        if len(cleaned) < 8:
            continue
        if cleaned.startswith(("#", "{", "<h", "<H")) or cleaned.startswith("```"):
            continue
        if cleaned not in bullets:
            bullets.append(cleaned)
        if len(bullets) >= limit:
            break
    return bullets


def _fill_skeleton(
    *,
    user_message: str,
    draft: str,
    plan: list[dict[str, str]],
    task_results: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Собрать отчёт без LLM: каркас плана + подстановка findings по разделам."""
    by_id = {
        str((item.get("task") or {}).get("id") or ""): item
        for item in task_results
        if isinstance(item, dict)
    }
    ordered: list[dict[str, Any]] = []
    seen: set[str] = set()
    for task in plan:
        tid = str(task.get("id") or "")
        if tid and tid in by_id:
            ordered.append(by_id[tid])
            seen.add(tid)
    for item in task_results:
        tid = str((item.get("task") or {}).get("id") or "")
        if tid and tid not in seen:
            ordered.append(item)

    highlight: list[str] = []
    followups: list[str] = []
    all_markers: list[str] = []
    section_parts: list[str] = []

    for idx, item in enumerate(ordered, start=1):
        task = item.get("task") or {}
        title = str(task.get("title") or f"Раздел {idx}")
        goal = str(task.get("goal") or "").strip()
        findings = str(item.get("findings") or "").strip()
        markers = _collect_markers(findings, extra=item.get("markers") or [])
        all_markers = _collect_markers("", extra=[*all_markers, *markers])

        if findings:
            highlight.extend(_first_bullets(findings, limit=1))
        else:
            followups.append(f"Дособрать раздел «{title}»" + (f" ({goal})" if goal else ""))

        section_parts.append(f"## {idx}. {title}")
        if goal:
            section_parts.append(f"*{goal}*")
            section_parts.append("")
        section_parts.append(findings or "_По этому разделу устойчивых тезисов не собрано._")
        section_parts.append("")
        for marker in markers:
            if marker not in findings:
                section_parts.append(marker)
                section_parts.append("")

    # Intro from analyst draft only as compact seed, not the whole answer.
    draft_seed = (draft or "").strip()
    if len(draft_seed) > 700:
        draft_seed = draft_seed[:700].rstrip() + "…"

    toc = "\n".join(
        f"{i}. {task.get('title')}" for i, task in enumerate(plan, start=1) if task.get("title")
    )
    parts: list[str] = [
        f"# Отчёт: {user_message.strip()[:120] or 'исследование'}",
        "",
        "## Краткий вывод",
    ]
    if highlight:
        parts.extend(f"- {item}" for item in highlight[:8])
    elif draft_seed:
        parts.append(draft_seed)
    else:
        parts.append("Ниже — разбор по разделам каркаса исследования.")
    parts.extend(["", "## Содержание", toc or "- (разделы не заданы)", ""])
    parts.extend(section_parts)

    orphan_markers = [m for m in all_markers if m not in "\n".join(section_parts)]
    if orphan_markers:
        parts.append("## Материалы")
        parts.extend(orphan_markers)
        parts.append("")

    parts.append("## Что проверить дальше")
    if followups:
        parts.extend(f"- {item}" for item in followups)
    else:
        parts.append("- Уточнить период или узкий срез, если нужен более точечный фокус.")

    report = "\n".join(parts).strip()
    steps = [
        {
            "phase": "fill_skeleton",
            "sections": len(ordered),
            "chars": len(report),
            "markers": len(all_markers),
            "researcher": True,
        }
    ]
    logger.info(
        "researcher fill_skeleton sections=%s chars=%s markers=%s",
        len(ordered),
        len(report),
        len(all_markers),
    )
    return report, steps


def _restore_markers(text: str, markers: list[str]) -> str:
    out = str(text or "")
    for marker in markers or []:
        value = str(marker or "").strip()
        if value and value not in out:
            out = f"{out}\n\n{value}"
    return out


def iter_researcher(
    *,
    user_message: str,
    draft: str,
    steps: list[dict[str, Any]],
    advanced: bool = False,
) -> Iterator[dict[str, Any]]:
    cfg = load_config()
    agent_cfg = cfg.get("agent") or {}
    steps_per_task = int(agent_cfg.get("researcher_steps_per_task") or 3)
    # Legacy knobs still honored as soft ceilings for steps inside one task.
    legacy_max = int(agent_cfg.get("researcher_max_steps") or 20)
    steps_per_task = max(2, min(steps_per_task, max(2, legacy_max // 2)))
    section_supervisor_steps = int(agent_cfg.get("supervisor_section_max_steps") or 4)

    research_steps: list[dict[str, Any]] = []
    tools_used = 0
    task_results: list[dict[str, Any]] = []
    sections_verified = 0

    yield _status("Составляю план исследования")
    plan, plan_steps = _make_plan(
        user_message=user_message,
        draft=draft,
        steps=steps,
    )
    research_steps.extend(plan_steps)
    yield _status(
        f"План: {len(plan)} задач",
        plan=[task["title"] for task in plan],
    )
    yield {
        "type": "research_plan",
        "plan": plan,
        "researcher": True,
        "ts": int(time.time() * 1000),
    }

    for idx, task in enumerate(plan, start=1):
        yield _status(f"Задача {idx}/{len(plan)}: {task['title']}", task_id=task["id"])
        task_findings = ""
        task_markers: list[str] = []
        task_local_steps: list[dict[str, Any]] = []
        task_tools = 0
        for event in _run_task(
            task=task,
            task_index=idx,
            tasks_total=len(plan),
            user_message=user_message,
            draft=draft,
            prior_findings=[
                {
                    "title": str((item.get("task") or {}).get("title") or ""),
                    "findings": str(item.get("findings") or ""),
                }
                for item in task_results
            ],
            max_steps=steps_per_task,
        ):
            if event.get("type") == "research_task_done":
                task_findings = str(event.get("findings") or "")
                task_markers = list(event.get("markers") or [])
                task_tools = int(event.get("tools_used") or 0)
                tools_used += task_tools
                for step in event.get("steps") or []:
                    research_steps.append(step)
                    task_local_steps.append(step)
                continue
            yield event

        verified = False
        if advanced and task_findings.strip():
            yield _status(
                f"Проверяю раздел {idx}/{len(plan)}: {task['title']}",
                task_id=task["id"],
                validating=True,
            )
            for event in iter_supervisor(
                user_message=user_message,
                draft=task_findings,
                steps=[*steps, *task_local_steps],
                preserve_detail=True,
                section_mode=True,
                section_title=task["title"],
                max_steps_override=section_supervisor_steps,
                enrich_visuals=True,
            ):
                if event.get("type") == "supervisor_done":
                    candidate = str(event.get("draft") or task_findings)
                    candidate = _restore_markers(candidate, task_markers)
                    # Keep original if supervisor emptied markers-only content badly.
                    if len(candidate) < int(len(task_findings) * 0.6):
                        candidate = _restore_markers(task_findings, task_markers)
                    task_findings = candidate
                    task_markers = _collect_markers(task_findings, extra=task_markers)
                    for step in event.get("steps") or []:
                        research_steps.append(
                            {
                                **step,
                                "task_id": task["id"],
                                "section_title": task["title"],
                                "researcher": True,
                            }
                        )
                    sections_verified += 1
                    verified = True
                    continue
                # Bubble media / status from section supervisor.
                if event.get("type") in {
                    "dialog",
                    "chart",
                    "dashboard",
                    "tool_start",
                    "tool_done",
                    "status",
                }:
                    event = {**event, "task_id": task["id"], "researcher": True}
                yield event

        task_results.append(
            {
                "task": task,
                "findings": task_findings,
                "markers": task_markers,
                "tools_used": task_tools,
                "verified": verified,
            }
        )

    yield _status("Собираю отчёт из каркаса")
    revised, synth_steps = _fill_skeleton(
        user_message=user_message,
        draft=draft,
        plan=plan,
        task_results=task_results,
    )
    research_steps.extend(synth_steps)
    research_steps.append(
        {
            "phase": "done",
            "plan": plan,
            "tasks_completed": len(task_results),
            "tools_used": tools_used,
            "sections_verified": sections_verified,
            "advanced": bool(advanced),
            "final_draft": revised[:4000],
            "researcher": True,
        }
    )

    yield {
        "type": "researcher_done",
        "draft": revised,
        "steps": research_steps,
        "tools_used": tools_used,
        "plan": plan,
        "sections_verified": sections_verified,
        "advanced": bool(advanced),
        "task_results": [
            {
                "id": (item.get("task") or {}).get("id"),
                "title": (item.get("task") or {}).get("title"),
                "findings": item.get("findings"),
                "markers": item.get("markers") or [],
                "verified": bool(item.get("verified")),
            }
            for item in task_results
        ],
        "ts": int(time.time() * 1000),
    }
