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
from ..tools.sql import dumps_tool_result
from .parse import parse_agent_action
from .prompts import agent_datetime_context

logger = logging.getLogger("genta.supervisor")

SUPERVISOR_SYSTEM = """Ты жёсткий аудитор-контролёр NAST. Ты НЕ «полируешь» текст — ты ловишь ошибки.

Менталитет: черновик аналитика подозревается во лжи/галлюцинациях, пока ты сам не подтвердил ключевые утверждения tools.

Правила:
1) Любая цифра, процент, сумма, количество, период, сравнение «больше/меньше», причинно-следственный вывод —
   либо независимо подтверждены твоим tool-запросом / логом tools, либо удалены / помечены «не подтверждено».
2) Не доверяй формулировкам черновика. Пересчитай сам через run_sql / glossary / другие tools.
3) Нельзя просто вернуть тот же черновик «как есть», если есть числовые или сравнительные утверждения
   и ты ещё не сделал ни одной независимой проверки.
4) Если лог tools противоречит черновику — правь черновик под факты, не под красивый текст.
5) Если данных не хватает — скажи прямо, что не хватает. Не додумывай.
6) На каждом шаге РОВНО один JSON без markdown:
   {"status":"Пересчитываю сборы за месяц","tool":"run_sql","args":{"query":"SELECT ..."}}
   {"final":"Проверенный ответ пользователю на русском markdown"}
7) status — от первого лица, простым языком, без SQL/имён таблиц.
8) Маркеры [[dialog:TRACK_ID]], [[chart:ID]] и [[dashboard:ID]] сохраняй в final
   отдельными строками там, где они стояли / где уместны (можно в середине).
9) В final не упоминай, что ты контролёр.
10) Если нашёл ошибку — исправь явно. Если уверенности нет — ослабь формулировку.
11) Язык final — только понятный пользователю деловой русский. Запрещены технические детали:
    SQL, таблицы/колонки, metadata, snake_case, tools и т.п.
    Техтермины не подсвечивай. Бизнес-цифры можно выделять HTML (assistant-hl / callout / kpi).
"""

RESEARCH_PRESERVE_HINT = """
Сейчас на проверке ПОДРОБНЫЙ исследовательский отчёт.
Критично:
- НЕ сокращай текст до краткого резюме;
- сохраняй структуру, разделы и объём;
- правь только ошибочные цифры/формулировки;
- маркеры [[dialog:/chart:/dashboard:]] оставляй на местах;
- final должен быть не короче черновика по смыслу и объёму;
- сохрани безопасный HTML-акцент (assistant-hl / assistant-callout / assistant-kpi), если он есть.
""".strip()

SECTION_PRESERVE_HINT = """
Сейчас на проверке ОДИН раздел исследовательского отчёта.
Критично:
- проверяй только цифры/выводы этого раздела;
- НЕ сжимай раздел до одного предложения;
- маркеры [[dialog:...]] / [[chart:...]] / [[dashboard:...]] обязательны сохранить;
- если уместны новые графики — можно share_chart / share_dashboard, но не удаляй старые маркеры;
- усили наглядность: HTML-подсветки ключевых цифр (assistant-hl--good/bad/warn) и callout;
- не пиши весь отчёт целиком, верни только проверенный текст раздела в final.
""".strip()

GUIDE_SYSTEM = """
Ты проверяющий аналитик NAST. Ты не пишешь ответ пользователю и не рисуешь графики.
Ты читаешь черновик другого агента и решаешь, можно ли его отдавать.

Правила:
1) Сам перепроверь ключевые цифры и логику через tools (run_sql, analyze_dialogs, domain_glossary).
2) Если черновик не отвечает на вопрос, цифра не сходится, период или фильтр пустые,
   или не хватает сравнения — не переписывай текст. Верни отказ и подсказку, что искать:
   {"reject":true,"hint":"Проверь, есть ли у этих звонков долговые метаданные. Оплату бери только оттуда, разговор — только из текста. Пустая дата в метриках не значит, что звонков не было."}
   hint — конкретные параметры и срез, простым языком, без SQL и имён таблиц.
3) Если факты сходятся и вопрос закрыт — прими черновик как есть:
   {"accept":true,"note":"кратко что проверено"}
4) Нельзя accept, пока не было хотя бы одной своей проверки tool, если в черновике есть цифры.
5) Не вызывай share_chart, share_dashboard, share_dialog. Не возвращай {"final":"..."}.
6) На каждом шаге ровно один JSON: tool, reject или accept.
""".strip()


ENRICH_VISUALS_HINT = """
После проверки фактов ДОБАВЬ наглядность (это часть продвинутого режима):
1) Если есть доли/сравнения/динамика и ещё нет графиков — вызови share_chart или share_dashboard,
   затем вставь маркеры в final.
2) В final используй ТОЛЬКО безопасный HTML (без ### и markdown-таблиц):
   <h3>...</h3>, <p>...</p>, <table><thead>...</thead><tbody>...</tbody></table>,
   <span class="assistant-hl assistant-hl--good|bad|warn">...</span>,
   <div class="assistant-callout assistant-callout--info">...</div>,
   <div class="assistant-kpi-row">...</div>
3) Не сокращай проверенные факты ради красоты. Не выдумывай новые цифры.
""".strip()

_CLAIM_RE = re.compile(
    r"(?P<num>\d{1,3}(?:[ \u00a0]\d{3})+|\d+(?:[.,]\d+)?)\s*(?P<unit>%|₽|руб\.?|тыс\.?|млн\.?)?",
    re.I,
)
_COMPARE_RE = re.compile(
    r"(больше|меньше|выше|ниже|вырос|упал|снизил|увеличил|падение|рост|конверси|сбор|оплат|недозвон|отказ)",
    re.I,
)


def _tools_catalog() -> str:
    return json.dumps(TOOL_SPECS, ensure_ascii=False, indent=2)


def _extract_claims(draft: str) -> list[str]:
    claims: list[str] = []
    seen: set[str] = set()
    for line in (draft or "").splitlines():
        text = line.strip(" -*\t")
        if not text:
            continue
        has_num = bool(_CLAIM_RE.search(text))
        has_cmp = bool(_COMPARE_RE.search(text))
        if not (has_num or has_cmp):
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        claims.append(text[:240])
        if len(claims) >= 12:
            break
    return claims


def _compress_steps(steps: list[dict[str, Any]], *, limit: int = 16) -> str:
    chunks: list[str] = []
    for item in steps[-limit:]:
        tool = item.get("tool")
        if not tool:
            continue
        preview = str(item.get("result_preview") or "")[:3500]
        args = item.get("args") or {}
        chunks.append(
            json.dumps(
                {"tool": tool, "args": args, "result_preview": preview},
                ensure_ascii=False,
            )
        )
    if not chunks:
        return "Лог tools пуст — значит почти всё в черновике неподтверждено."
    return "\n".join(chunks)


def _needs_independent_check(draft: str) -> bool:
    return bool(_extract_claims(draft))


def iter_supervisor(
    *,
    user_message: str,
    draft: str,
    steps: list[dict[str, Any]],
    preserve_detail: bool = False,
    section_mode: bool = False,
    section_title: str = "",
    max_steps_override: int | None = None,
    enrich_visuals: bool = False,
    guide_search: bool = False,
) -> Iterator[dict[str, Any]]:
    cfg = load_config()
    agent_cfg = cfg.get("agent") or {}
    if max_steps_override is not None:
        max_steps = max(2, int(max_steps_override))
    elif section_mode:
        max_steps = max(2, int(agent_cfg.get("supervisor_section_max_steps") or 4))
    else:
        max_steps = int(agent_cfg.get("supervisor_max_steps") or 8)
    if enrich_visuals:
        max_steps = max(max_steps, 6 if section_mode else 10)
    claims = _extract_claims(draft)
    require_tools = _needs_independent_check(draft)
    independent_tools = 0
    draft_text = draft.strip()
    keep_length = preserve_detail or section_mode
    min_ratio = 0.6 if section_mode else 0.75
    min_final_chars = int(len(draft_text) * min_ratio) if keep_length else 0

    claims_block = (
        "Ключевые утверждения черновика, которые ОБЯЗАН перепроверить:\n"
        + "\n".join(f"- {c}" for c in claims)
        if claims
        else "Числовых утверждений мало — всё равно проверь логику и не выдумывай."
    )

    system = (
        f"{agent_datetime_context()}\n\n"
        f"{GUIDE_SYSTEM if guide_search else SUPERVISOR_SYSTEM}\n\n"
        f"Доступные tools:\n{_tools_catalog()}"
    )
    if section_mode:
        system = f"{system}\n\n{SECTION_PRESERVE_HINT}"
    elif preserve_detail:
        system = f"{system}\n\n{RESEARCH_PRESERVE_HINT}"
    if enrich_visuals and not guide_search:
        system = f"{system}\n\n{ENRICH_VISUALS_HINT}"

    section_line = f"Раздел отчёта: {section_title}\n\n" if section_title else ""
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": system,
        },
        {
            "role": "user",
            "content": (
                f"Вопрос пользователя:\n{user_message.strip()}\n\n"
                f"{section_line}"
                f"Черновик ответа (подозрительный):\n{draft_text}\n\n"
                f"{claims_block}\n\n"
                f"Лог tools основного агента (неполная улика, перепроверь сам):\n"
                f"{_compress_steps(steps, limit=10 if section_mode else 16)}\n\n"
                + (
                    "Сначала вызови tools и пересчитай ключевые факты. "
                    "Потом либо {\"reject\":true,\"hint\":\"что ещё поискать\"}, "
                    "либо {\"accept\":true,\"note\":\"что сошлось\"}. "
                    "Текст ответа пользователю не пиши."
                    if guide_search
                    else "Сначала вызови tools и пересчитай ключевые факты. "
                    "Только после независимой проверки верни "
                    '{"final":"исправленный ответ"}.'
                )
                + (
                    f" Важно: final ≥ {min_final_chars} символов"
                    + (", только этот раздел" if section_mode else ", без сжатия отчёта")
                    + "; сохрани маркеры графиков/диалогов."
                    if keep_length
                    else ""
                )
                + (
                    " После проверки добавь визуализацию (share_chart/share_dashboard) "
                    "и HTML-акценты ключевых цифр, если их ещё нет."
                    if enrich_visuals
                    else ""
                )
            ),
        },
    ]

    supervisor_steps: list[dict[str, Any]] = []
    revised = draft_text
    accepted = not guide_search
    hint = ""

    yield {
        "type": "status",
        "status": "validating",
        "label": "Жёстко проверяю ответ",
        "ts": int(time.time() * 1000),
    }

    for step_idx in range(1, max_steps + 1):
        yield {
            "type": "status",
            "status": "validating",
            "label": "Перепроверяю факты",
            "step": step_idx,
            "ts": int(time.time() * 1000),
        }
        raw = chat_messages(messages)
        action = parse_agent_action(raw)
        logger.info(
            "supervisor step=%s keys=%s tools_done=%s",
            step_idx,
            list(action.keys()),
            independent_tools,
        )

        if action.get("error") == "empty_tool":
            messages.append({"role": "assistant", "content": raw or ""})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Пустой tool — это не ответ. "
                        + (
                            'Верни tool, {"reject":true,"hint":"..."} или {"accept":true}.'
                            if guide_search
                            else 'Верни tool с именем или {"final":"..."}.'
                        )
                    ),
                }
            )
            continue

        if guide_search and (action.get("accept") or action.get("reject")):
            if action.get("reject") or not action.get("accept"):
                hint = str(action.get("hint") or "").strip() or (
                    "Ответ пока не закрывает вопрос. Уточни срез и пересчитай ключевые цифры."
                )
                if require_tools and independent_tools < 1 and step_idx < max_steps:
                    messages.append({"role": "assistant", "content": raw or ""})
                    messages.append(
                        {
                            "role": "user",
                            "content": "Сначала сам перепроверь цифры tool-запросом, потом reject или accept.",
                        }
                    )
                    continue
                accepted = False
                supervisor_steps.append(
                    {
                        "step": step_idx,
                        "rejected": True,
                        "hint": hint,
                        "raw": (raw or "")[:2000],
                        "supervisor": True,
                    }
                )
                break
            if require_tools and independent_tools < 1 and step_idx < max_steps:
                messages.append({"role": "assistant", "content": raw or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": "Нельзя accept без своей проверки. Вызови tool и пересчитай ключевые цифры.",
                    }
                )
                continue
            accepted = True
            hint = ""
            revised = draft_text
            supervisor_steps.append(
                {
                    "step": step_idx,
                    "accepted": True,
                    "note": str(action.get("note") or ""),
                    "raw": (raw or "")[:2000],
                    "supervisor": True,
                }
            )
            break

        if action.get("ask_advanced") or action.get("ask_user"):
            messages.append({"role": "assistant", "content": raw or ""})
            messages.append(
                {
                    "role": "user",
                    "content": 'Верни только tool или {"final":"..."} без ask_*.',
                }
            )
            continue

        if "final" in action and guide_search:
            messages.append({"role": "assistant", "content": raw or ""})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Текст ответа пишет другой агент. "
                        'Верни {"accept":true} или {"reject":true,"hint":"что ещё поискать"}.'
                    ),
                }
            )
            continue

        if "final" in action:
            # Запрет «штампа» без независимой проверки.
            if require_tools and independent_tools < 1 and step_idx < max_steps:
                messages.append({"role": "assistant", "content": raw or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "ОТКЛОНЕНО: нельзя принимать final без собственной проверки. "
                            "Вызови run_sql (или другой tool) и пересчитай хотя бы ключевые цифры "
                            "из списка утверждений. После этого можно final."
                        ),
                    }
                )
                supervisor_steps.append(
                    {
                        "step": step_idx,
                        "rejected_final": True,
                        "reason": "no_independent_tools",
                        "raw": (raw or "")[:2000],
                        "supervisor": True,
                    }
                )
                continue

            candidate = str(action.get("final") or "").strip()
            if not candidate:
                messages.append({"role": "assistant", "content": raw or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": 'final пустой. Верни {"final":"проверенный ответ"}.',
                    }
                )
                continue

            if keep_length and min_final_chars and len(candidate) < min_final_chars:
                supervisor_steps.append(
                    {
                        "step": step_idx,
                        "rejected_final": True,
                        "reason": "shrunk_research_report",
                        "candidate_chars": len(candidate),
                        "min_chars": min_final_chars,
                        "section_mode": section_mode,
                        "supervisor": True,
                    }
                )
                if step_idx < max_steps:
                    messages.append({"role": "assistant", "content": raw or ""})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"ОТКЛОНЕНО: final слишком короткий ({len(candidate)} < {min_final_chars}). "
                                + (
                                    "Это раздел отчёта — не сжимай. Верни полный текст раздела с правками."
                                    if section_mode
                                    else "Это подробный отчёт — не сжимай. Верни полный текст с правками цифр."
                                )
                                + " Маркеры [[chart:/dashboard:/dialog:]] сохрани."
                            ),
                        }
                    )
                    continue
                # На последнем шаге лучше оставить подробный черновик, чем крошечный final.
                revised = draft_text
                break

            # Если почти дословно скопировал длинный черновик без правок и почти без tools —
            # потребуй явно отметить, что проверено, либо поправить.
            if (
                require_tools
                and independent_tools < 2
                and candidate == draft_text
                and step_idx < max_steps
            ):
                messages.append({"role": "assistant", "content": raw or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "ОТКЛОНЕНО: final совпадает с черновиком 1-в-1 при слабой проверке. "
                            "Сделай ещё один независимый run_sql по спорному утверждению "
                            "или явно удали/ослабь неподтверждённые цифры, затем final."
                        ),
                    }
                )
                supervisor_steps.append(
                    {
                        "step": step_idx,
                        "rejected_final": True,
                        "reason": "rubber_stamp",
                        "raw": (raw or "")[:2000],
                        "supervisor": True,
                    }
                )
                continue

            revised = candidate
            supervisor_steps.append(
                {
                    "step": step_idx,
                    "final_draft": revised,
                    "independent_tools": independent_tools,
                    "raw": (raw or "")[:2000],
                    "supervisor": True,
                }
            )
            break

        tool_name = str(action.get("tool") or "")
        if not tool_name:
            messages.append({"role": "assistant", "content": raw or ""})
            messages.append(
                {
                    "role": "user",
                    "content": 'Нужен JSON: {"status":"...","tool":...,"args":...} или {"final":"..."}.',
                }
            )
            continue

        tool_args = action.get("args") if isinstance(action.get("args"), dict) else {}
        label = str(action.get("status") or "Перепроверяю факты").strip() or "Перепроверяю факты"
        yield {
            "type": "tool_start",
            "status": "tool",
            "label": label,
            "tool": tool_name,
            "args": tool_args,
            "step": step_idx,
            "supervisor": True,
            "ts": int(time.time() * 1000),
        }
        result = run_tool(tool_name, tool_args)
        result_text = dumps_tool_result(result)
        ok = not (isinstance(result, dict) and result.get("ok") is False) and not (
            isinstance(result, dict) and result.get("error")
        )
        independent_tools += 1
        if tool_name == "share_dialog" and isinstance(result, dict) and result.get("ok"):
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
                "supervisor": True,
                "ts": int(time.time() * 1000),
            }
        if tool_name == "share_chart" and isinstance(result, dict) and result.get("ok"):
            chart = result.get("chart") if isinstance(result.get("chart"), dict) else None
            if chart:
                yield {
                    "type": "chart",
                    "chart_id": chart.get("chart_id") or result.get("chart_id"),
                    "chart": chart,
                    "supervisor": True,
                    "ts": int(time.time() * 1000),
                }
        if tool_name == "share_dashboard" and isinstance(result, dict) and result.get("ok"):
            dashboard = result.get("dashboard") if isinstance(result.get("dashboard"), dict) else None
            if dashboard:
                yield {
                    "type": "dashboard",
                    "dashboard_id": dashboard.get("dashboard_id") or result.get("dashboard_id"),
                    "dashboard": dashboard,
                    "supervisor": True,
                    "ts": int(time.time() * 1000),
                }
                for chart in dashboard.get("charts") or []:
                    if isinstance(chart, dict) and chart.get("chart_id"):
                        yield {
                            "type": "chart",
                            "chart_id": chart.get("chart_id"),
                            "chart": chart,
                            "supervisor": True,
                            "ts": int(time.time() * 1000),
                        }
        yield {
            "type": "tool_done",
            "status": "analyzing",
            "label": "Сверяю с фактами",
            "tool": tool_name,
            "ok": ok,
            "step": step_idx,
            "supervisor": True,
            "ts": int(time.time() * 1000),
        }
        supervisor_steps.append(
            {
                "step": step_idx,
                "tool": tool_name,
                "args": tool_args,
                "result_preview": result_text[:5000],
                "raw": (raw or "")[:2000],
                "supervisor": True,
            }
        )
        messages.append({"role": "assistant", "content": json.dumps(action, ensure_ascii=False)})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Результат твоей независимой проверки `{tool_name}`:\n{result_text}\n\n"
                    "Сравни с черновиком. Если есть ещё сомнительные цифры — проверь следующим tool. "
                    'Иначе верни {"final":"исправленный ответ только на подтверждённых фактах"}.'
                ),
            }
        )
    else:
        messages.append(
            {
                "role": "user",
                "content": (
                    "Лимит шагов. Верни {"
                    '"final":"ответ ТОЛЬКО по подтверждённому; '
                    'неподтверждённое убери или пометь"}.'
                ),
            }
        )
        raw = chat_messages(messages)
        action = parse_agent_action(raw)
        candidate = str(action.get("final") or "").strip()
        if candidate and not (
            keep_length and min_final_chars and len(candidate) < min_final_chars
        ):
            revised = candidate
        elif require_tools and independent_tools == 0 and not keep_length:
            revised = (
                "Не удалось надёжно проверить черновик: не хватило независимой сверки по данным. "
                "Переформулируйте вопрос или включите продвинутый режим ещё раз."
            )
        elif keep_length and min_final_chars and candidate and len(candidate) < min_final_chars:
            revised = draft_text
        supervisor_steps.append(
            {
                "step": max_steps + 1,
                "final_draft": revised,
                "forced": True,
                "independent_tools": independent_tools,
                "raw": (raw or "")[:2000],
                "section_mode": section_mode,
                "supervisor": True,
            }
        )

    if keep_length and min_final_chars and len(revised) < min_final_chars:
        logger.warning(
            "supervisor kept research draft: revised=%s < min=%s section=%s",
            len(revised),
            min_final_chars,
            section_mode,
        )
        revised = draft_text

    if guide_search and not accepted and not hint:
        hint = "Проверка не завершилась. Пересчитай ключевые цифры другим срезом и дополни ответ."
        revised = draft_text

    yield {
        "type": "supervisor_done",
        "draft": revised,
        "steps": supervisor_steps,
        "independent_tools": independent_tools,
        "claims": claims,
        "preserve_detail": preserve_detail,
        "section_mode": section_mode,
        "section_title": section_title,
        "accepted": accepted,
        "hint": hint,
        "guide_search": guide_search,
        "ts": int(time.time() * 1000),
    }
