#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
PORT=8766
URL="http://127.0.0.1:${PORT}"

cd "$APP_DIR"
export PYTHONPATH="${APP_DIR}/src${PYTHONPATH:+:$PYTHONPATH}"

if lsof -iTCP:"$PORT" -sTCP:LISTEN -t >/dev/null 2>&1; then
  open "$URL"
  exit 0
fi

echo "Starting Keeper at ${URL} ..."
echo "Keep this window open while using Keeper (press Ctrl+C to stop)."
exec .venv/bin/python -m photodeclutter.cli serve --port "$PORT" --open
