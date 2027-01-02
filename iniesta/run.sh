#!/usr/bin/env bash
# iniesta — wake the little engine of tales.
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8020}"
HOST="${HOST:-127.0.0.1}"
OPEN="${OPEN:-1}"

if [ ! -d .venv ]; then
  echo "· first run: creating iniesta/.venv (reusing system torch)…"
  python3 -m venv --system-site-packages .venv
  .venv/bin/pip install --quiet --disable-pip-version-check -r requirements.txt
fi

case "$HOST" in
  0.0.0.0|::)
    if [ -z "${INIESTA_API_TOKEN:-}" ]; then
      echo "· WARNING: binding to ${HOST} with no INIESTA_API_TOKEN set."
      echo "  Anyone who can reach this port can spend your CPU weaving tales."
      echo "  Set INIESTA_API_TOKEN, or keep HOST=127.0.0.1 behind a reverse proxy."
    fi
    ;;
esac

URL="http://127.0.0.1:${PORT}/"
echo "· iniesta is lighting the lantern at ${URL} (bind ${HOST}:${PORT})"
if [ "${OPEN}" = "1" ] && command -v xdg-open >/dev/null 2>&1; then
  ( sleep 1.2; xdg-open "${URL}" >/dev/null 2>&1 || true ) &
fi
exec .venv/bin/python -m uvicorn server.main:app --host "$HOST" --port "$PORT"
