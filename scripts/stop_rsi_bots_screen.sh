#!/bin/zsh
set -euo pipefail

# Stop all detached local lanes without touching code, data, or cloud service
# assets. This is the local operational counterpart to start_rsi_bots_screen.sh.
for session_name in pm_rsi5_live pm_rsi5_paper pm_rsi15_paper; do
  if screen -list | rg -q "[[:space:]]${session_name}[[:space:]]"; then
    echo "stopping $session_name"
    screen -S "$session_name" -X quit
  fi
done
