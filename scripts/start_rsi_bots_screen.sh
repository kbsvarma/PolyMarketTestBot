#!/bin/zsh
set -euo pipefail

ROOT="/Users/varmakammili/Documents/GitHub/PolyMarketTestBot"
SUPERVISOR="$ROOT/scripts/run_rsi_bot_supervised.sh"

start_screen_lane() {
  local session_name="$1"
  local lane="$2"

  # Session names are stable on purpose so operators can inspect or attach to a
  # lane by name rather than hunting for a transient PID.
  if screen -list | rg -q "[[:space:]]${session_name}[[:space:]]"; then
    echo "[$lane] screen session $session_name already running"
    return 0
  fi

  echo "[$lane] starting screen session $session_name"
  screen -dmS "$session_name" /bin/zsh "$SUPERVISOR" "$lane"
}

cd "$ROOT"
chmod +x "$SUPERVISOR"

# Start all three operational lanes explicitly. We keep this file small and
# declarative so the local bring-up path is obvious during incidents.
start_screen_lane "pm_rsi5_live" "rsi5-live"
start_screen_lane "pm_rsi5_paper" "rsi5-paper"
start_screen_lane "pm_rsi15_paper" "rsi15-paper"
