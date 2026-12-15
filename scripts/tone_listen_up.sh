#!/usr/bin/env bash
set -euo pipefail
ROOT="/mnt/data/NAST3"
PY="$ROOT/tAnalyze/results/gpu_contention_smoke/.venv-tone/bin/python"
SCRIPT="$ROOT/genta/scripts/tone_listen_server.py"
PORT="${TONE_LISTEN_PORT:-8011}"
LOG="${TONE_LISTEN_LOG:-/tmp/tone_listen_server.log}"

if [[ ! -x "$PY" ]]; then
  echo "tone venv python not found: $PY" >&2
  exit 1
fi

if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "tone-listen already up on :${PORT}"
  exit 0
fi

nohup "$PY" "$SCRIPT" --host 127.0.0.1 --port "$PORT" >"$LOG" 2>&1 &
echo $! > /tmp/tone_listen_server.pid
echo "starting tone-listen pid=$(cat /tmp/tone_listen_server.pid) log=$LOG"

for _ in $(seq 1 60); do
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "tone-listen ready on :${PORT}"
    exit 0
  fi
  sleep 1
done

echo "tone-listen failed to become ready; see $LOG" >&2
exit 1
