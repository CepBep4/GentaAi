#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ -z "${POSTGRES_HOST:-}" ]]; then
  if docker inspect nast3-postgres >/dev/null 2>&1; then
    POSTGRES_HOST="$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' nast3-postgres | awk 'NF{print; exit}')"
  fi
  if [[ -z "${POSTGRES_HOST:-}" ]]; then
    POSTGRES_HOST="172.23.0.2"
  fi
  export POSTGRES_HOST
fi

echo "POSTGRES_HOST=${POSTGRES_HOST}"

docker compose up -d --build

echo ""
echo "Genta поднимается..."
echo "  API:  http://127.0.0.1:${GENTA_PORT:-8007}/api/health"
echo "  Ask:  POST /api/assistant/ask"
echo "  Логи: docker compose logs -f genta"
