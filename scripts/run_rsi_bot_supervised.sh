#!/bin/zsh
set -uo pipefail

# Local-runtime supervisor:
# - one detached screen session per lane
# - auto-restarts the bot if the Python process exits
# - keeps local operations independent from the Codex/Desktop parent session
ROOT="/Users/varmakammili/Documents/GitHub/PolyMarketTestBot"
PY="/opt/anaconda3/bin/python3"
lane="${1:-}"

if [[ -z "$lane" ]]; then
  echo "usage: $0 <rsi5-live|rsi5-paper|rsi15-paper>" >&2
  exit 64
fi

case "$lane" in
  rsi5-live)
    export POLY_RSI5_ENV_PATH="$ROOT/.env.polymarket_rsi5"
    log_dir="$ROOT/logs/polymarket_rsi5_bot"
    cmd=("$PY" "-u" "run_polymarket_rsi5_bot.py")
    ;;
  rsi5-paper)
    export POLY_RSI5_ENV_PATH="$ROOT/.env.polymarket_rsi5.paper"
    log_dir="$ROOT/logs/polymarket_rsi5_bot_paper"
    cmd=("$PY" "-u" "run_polymarket_rsi5_bot.py")
    ;;
  rsi15-paper)
    export POLY_RSI15_ENV_PATH="$ROOT/.env.polymarket_rsi15"
    log_dir="$ROOT/logs/polymarket_rsi15_bot"
    cmd=("$PY" "-u" "run_polymarket_rsi15_bot.py")
    ;;
  *)
    echo "unknown lane: $lane" >&2
    exit 64
    ;;
esac

mkdir -p "$log_dir"
supervisor_log="$log_dir/supervisor.log"
runner_log="$log_dir/runner.log"
runner_err="$log_dir/runner.err.log"

cd "$ROOT"

while true; do
  # Supervisor log records each launch/exit cycle so we can distinguish
  # "bot died once and restarted" from "bot never launched at all."
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] lane=$lane launch" >> "$supervisor_log"
  "${cmd[@]}" >> "$runner_log" 2>> "$runner_err"
  status=$?
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] lane=$lane exit status=$status" >> "$supervisor_log"
  # Small backoff prevents rapid tight-loop restarts if a lane is broken.
  sleep 5
done
