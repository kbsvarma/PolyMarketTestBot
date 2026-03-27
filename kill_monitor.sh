#!/usr/bin/env bash
set -euo pipefail

ROOT="/Users/varmakammili/Documents/GitHub/PolyMarketTestBot"

echo "[kill] stopping known PolyMarketTestBot monitors and live runners..."

# Repo-local monitor / wrapper processes
pkill -f "$ROOT/monitor_bot.sh" 2>/dev/null || true
pkill -f "$ROOT/scripts/run_live_capped.sh" 2>/dev/null || true

# Direct crypto-instance runners we have used in this repo
pkill -f "main.py --execute-crypto-instance polymarket_btc_5m" 2>/dev/null || true
pkill -f "main.py --execute-crypto-instance polymarket_btc_5m_simple" 2>/dev/null || true
pkill -f "main.py --execute-crypto-instance polymarket_btc_15m" 2>/dev/null || true

# Observer processes that can confuse state during incident handling
pkill -f "main.py --observe-crypto" 2>/dev/null || true

echo "[kill] done. Remaining matching processes:"
ps -ax 2>/dev/null | rg "monitor_bot|run_live_capped|execute-crypto-instance polymarket_btc_5m|execute-crypto-instance polymarket_btc_5m_simple|execute-crypto-instance polymarket_btc_15m|observe-crypto" || true
