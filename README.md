# GentaAi

AI-ассистент для аналитики звонков: FastAPI + Ollama + Postgres (read-only SQL tools).

## Быстрый старт

```bash
cp .env.example .env
# заполните POSTGRES_* и при необходимости правьте config/settings.json

./up.sh
# API:  http://127.0.0.1:8007/api/health
# Ask:  POST /api/assistant/ask
```

Остановка:

```bash
./down.sh
```

## Структура

| Путь | Назначение |
|------|------------|
| `app/` | FastAPI-приложение, агент, tools, LLM |
| `config/settings.json` | Порт, Postgres, Ollama, лимиты агента |
| `data/` | Локальные чаты ассистента (не в git) |
| `scripts/` | Smoke / вспомогательные скрипты |

## Требования

- Docker + Docker Compose
- Доступный Postgres с нужными таблицами
- Ollama с моделью из `config/settings.json` (по умолчанию `gemma4:31b`)
