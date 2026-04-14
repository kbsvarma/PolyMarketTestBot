#!/usr/bin/env bash
set -euo pipefail

# Keep the dashboard launcher separate from the bot services so we can bind it
# to localhost on the VM and expose it only through an SSH tunnel.
ROOT="${POLY_BOT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
STREAMLIT_BIN="${STREAMLIT_BIN:-$ROOT/.venv/bin/streamlit}"
APP_PATH="${POLY_DASHBOARD_APP:-$ROOT/app/polymarket_bot_dashboard.py}"
HOST="${POLY_DASHBOARD_HOST:-${STREAMLIT_SERVER_ADDRESS:-127.0.0.1}}"
PORT="${POLY_DASHBOARD_PORT:-${STREAMLIT_SERVER_PORT:-8501}}"

if [[ ! -x "$STREAMLIT_BIN" ]]; then
  echo "streamlit executable not found: $STREAMLIT_BIN" >&2
  exit 72
fi

if [[ ! -f "$APP_PATH" ]]; then
  echo "dashboard entrypoint not found: $APP_PATH" >&2
  exit 66
fi

cd "$ROOT"
exec "$STREAMLIT_BIN" run "$APP_PATH" \
  --server.headless true \
  # We deliberately keep the dashboard private on the host; operators should
  # tunnel it over SSH instead of exposing it directly to the internet.
  --server.address "$HOST" \
  --server.port "$PORT" \
  --server.fileWatcherType none \
  --browser.gatherUsageStats false
