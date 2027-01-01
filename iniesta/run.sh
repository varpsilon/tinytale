#!/usr/bin/env bash
# iniesta — wake the little engine of tales.
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8020}"
OPEN="${OPEN:-1}"

if [ ! -d .venv ]; then
  echo "· first run: creating iniesta/.venv (reusing system torch)…"
  python3 -m venv --system-site-packages .venv
  .venv/bin/pip install --quiet --disable-pip-version-check -r requirements.txt
fi

URL="http://127.0.0.1:${PORT}/"
echo "· iniesta is lighting the lantern at ${URL}"
if [ "${OPEN}" = "1" ] && command -v xdg-open >/dev/null 2>&1; then
  ( sleep 1.2; xdg-open "${URL}" >/dev/null 2>&1 || true ) &
fi
exec .venv/bin/python -m uvicorn server.main:app --host 127.0.0.1 --port "${PORT}"
