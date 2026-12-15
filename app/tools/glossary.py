from __future__ import annotations

GLOSSARY_TEXT = """
# Домен NAST (взыскание / колл-центр)

## Главные таблицы
- calls — звонки: track_id, operator, creditor, transcript, ai (JSONB результат ИИ), metadata (JSONB), created_at, has_debt_metadata.
- mvr_call_metrics — денормализованные метрики по звонку (1:1 по track_id): статусы, результативность, эмоции, отказы, этика, FZ.
- analytics_reports / analytics_report_blocks / analytics_report_sheets — готовые отчёты и их блоки.

## Что люди называют «сборы» / «оплаты»
В отчётах NAST «сбор» считается по metadata звонка, а не по status_raw:
- дата оплаты: metadata->'debt_state'->>'payment_date' или metadata->'payment_state'->>'payment_date'
  (иногда вложенность metadata->'metadata'->...).
- сумма: metadata->'debt_state'->>'payment_amount' или metadata->'payment_state'->>'payment_amount'.
- обычно нужен JOIN calls ↔ mvr_call_metrics по track_id.
- has_debt_metadata = true — у звонка есть долговые метаданные.

## Обещания / статусы диалога (mvr_call_metrics)
- status_raw — текстовый статус ИИ (например: «обещание оплаты», «оплатит позже», «отказ от оплаты», «уже оплатил», «недозвон» и т.п.).
- resultative — флаг результативности.
- intent_payment — намерение оплаты (часто «да»/пусто/другое).
- nedozvon — недозвон.
- refusal_reasons / refusals_canon / refusals_categories — причины отказа.
- efficiency_1_5 — оценка эффективности 1..5.
- computed_at — когда посчитаны метрики, не когда звонили.
- call_date пустая у всех строк. Период звонка — только calls.created_at через JOIN по track_id.
  Ноль строк по call_date не означает, что звонков не было.
- Перед разбором звонка или диалога вызови analyze_dialogs: там, какие слои есть у записи и что из них можно вывести.

## Как исследовать вопрос «почему нет сборов за месяц»
1) domain_glossary / list_tables / describe_table при необходимости.
2) Сравнить объём звонков за текущий месяц vs прошлый (calls.created_at).
3) Посчитать оплаты по payment_date/payment_amount за оба периода
   (фильтр периода лучше по payment_date, не только по created_at звонка).
4) Разложить: недозвоны, отказы, обещания, already paid, доля has_debt_metadata.
5) Если nedozvon≈100%, но оплаты есть — проверь, не «хвосты» ли это прошлых payment_date.
6) Разрез по operator / creditor при аномалии.
7) Ответить фактами из данных, без выдуманных чисел. Пользователю — простым языком, без SQL/полей.

## Диалоги и графики в чате
- Чтобы пользователь мог послушать звонок в чате — share_dialog(track_id) и маркер [[dialog:TRACK_ID]].
- Графики в чате (как в отчётах): share_chart(title, chart_type=donut|pie|bar|hline|line|curve, items=[...])
  и маркер [[chart:ID]] из результата. Можно несколько графиков за один ответ.
  line = ломаная, curve = сглаженная кривая (динамика по периодам).
- Несколько графиков блоком: share_dashboard(title, charts=[...]) и маркер [[dashboard:ID]].
- Маркеры вставляй в нужное место ответа (середина/начало/конец), не только в конец.
- В продвинутом режиме оформляй ответ HTML (не markdown ### / | таблицы |):
  <h3>, <p>, <table>…</table>,
  <span class="assistant-hl assistant-hl--good|bad|warn">цифра</span>,
  <div class="assistant-callout">вывод</div>, <div class="assistant-kpi-row">...</div>.
- track_id бери из calls / mvr_call_metrics, не выдумывай.
- Текст звонка для анализа бери из calls.transcript / SQL, не «прослушивай» сам.

## Правила ответов
- Опирайся только на результаты tools.
- Если данных мало — так и скажи.
- Даты в SQL: опирайся на блок «Актуальные дата и время» в system; используй NOW(),
  date_trunc('month', ...), INTERVAL — не угадывай год/месяц.
- В ответе пользователю не показывай технические детали (таблицы, поля, SQL, JSON).
""".strip()


def domain_glossary() -> dict:
    return {"glossary": GLOSSARY_TEXT}
