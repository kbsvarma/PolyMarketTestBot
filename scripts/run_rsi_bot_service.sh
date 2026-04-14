#!/usr/bin/env bash
set -euo pipefail

# This is the Linux/systemd entrypoint for one RSI bot lane. It exists so the
# service units do not need to know anything about lane-specific env files or
# log directories; those concerns stay centralized here.
ROOT="${POLY_BOT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
BASE_ENV_PATH="${POLY_BASE_ENV_PATH:-$ROOT/.env}"
lane="${1:-}"

usage() {
  echo "usage: $0 <rsi5-live|rsi5-paper|rsi15-paper>" >&2
  exit 64
}

if [[ -z "$lane" ]]; then
  usage
fi

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "python executable not found: $PYTHON_BIN" >&2
  exit 72
fi

case "$lane" in
  rsi5-live)
    # Live and paper intentionally use different env files so the cloud host can
    # run both lanes side by side without stomping paths or trading flags.
    lane_env="${POLY_RSI5_ENV_PATH:-$ROOT/.env.polymarket_rsi5}"
    export POLY_RSI5_ENV_PATH="$lane_env"
    log_dir="$ROOT/logs/polymarket_rsi5_bot"
    cmd=("$PYTHON_BIN" "-u" "$ROOT/run_polymarket_rsi5_bot.py")
    ;;
  rsi5-paper)
    lane_env="${POLY_RSI5_ENV_PATH:-$ROOT/.env.polymarket_rsi5.paper}"
    export POLY_RSI5_ENV_PATH="$lane_env"
    log_dir="$ROOT/logs/polymarket_rsi5_bot_paper"
    cmd=("$PYTHON_BIN" "-u" "$ROOT/run_polymarket_rsi5_bot.py")
    ;;
  rsi15-paper)
    lane_env="${POLY_RSI15_ENV_PATH:-$ROOT/.env.polymarket_rsi15}"
    export POLY_RSI15_ENV_PATH="$lane_env"
    log_dir="$ROOT/logs/polymarket_rsi15_bot"
    cmd=("$PYTHON_BIN" "-u" "$ROOT/run_polymarket_rsi15_bot.py")
    ;;
  *)
    usage
    ;;
esac

if [[ ! -f "$lane_env" ]]; then
  echo "lane env file not found: $lane_env" >&2
  exit 66
fi

if [[ ! -f "$BASE_ENV_PATH" ]]; then
  echo "warning: shared env file not found: $BASE_ENV_PATH" >&2
fi

mkdir -p "$log_dir"
launcher_log="$log_dir/launcher.log"
runner_log="$log_dir/runner.log"
runner_err="$log_dir/runner.err.log"

# launcher.log captures service-entry lifecycle events while runner.log /
# runner.err.log capture the bot process itself. Splitting those logs makes
# service-level failures easier to debug on a remote VM.
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] lane=$lane start pid=$$ root=$ROOT env=$lane_env" >> "$launcher_log"
cd "$ROOT"
"${cmd[@]}" >> "$runner_log" 2>> "$runner_err"
status=$?
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] lane=$lane exit status=$status pid=$$" >> "$launcher_log"
exit "$status"
