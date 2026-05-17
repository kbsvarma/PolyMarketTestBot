#!/usr/bin/env python3
"""Entry point — S&P 500 / Nasdaq hourly bracket paper-mode bot.

Usage:
  python -m scripts.run_sp500_paper                  # both lanes (sp500 + ndx)
  python -m scripts.run_sp500_paper --lane sp500     # SP500 only
  python -m scripts.run_sp500_paper --lane ndx       # Nasdaq only

Logs per lane:
  logs/<lane>_signal_events.jsonl       — fired signals
  logs/<lane>_signal_evaluations.jsonl  — every poll-cycle gate eval
  logs/<lane>_bracket_trades.jsonl      — Phase 1/2 fills + exits + settlements
  logs/<lane>_ladder_arb.jsonl          — detected ladder-arb opportunities
  data/<lane>_bracket_daily_summary.json — rolling PnL summary
"""
from __future__ import annotations

import argparse
import asyncio
import signal as signal_mod
import sys

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

from src.sp500_bracket.config import SPBracketConfig, make_nasdaq_config
from src.sp500_bracket.lanes import MultiLaneOrchestrator
from src.sp500_bracket.runner import SPBracketRunner


async def _run_orchestrator(orch: MultiLaneOrchestrator) -> int:
    loop = asyncio.get_event_loop()
    for sig in (signal_mod.SIGINT, signal_mod.SIGTERM):
        try:
            loop.add_signal_handler(sig, lambda: asyncio.create_task(orch.close()))
        except NotImplementedError:
            pass
    try:
        await orch.run()
    finally:
        await orch.close()
    return 0


async def _run_single(runner: SPBracketRunner) -> int:
    loop = asyncio.get_event_loop()
    for sig in (signal_mod.SIGINT, signal_mod.SIGTERM):
        try:
            loop.add_signal_handler(sig, lambda: asyncio.create_task(runner.close()))
        except NotImplementedError:
            pass
    try:
        await runner.run()
    finally:
        await runner.close()
    return 0


def _build_config(lane: str) -> SPBracketConfig:
    if lane == "ndx":
        return make_nasdaq_config()
    return SPBracketConfig()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run S&P / Nasdaq bracket bot (paper)")
    parser.add_argument("--lane", choices=["sp500", "ndx", "both"], default="both")
    parser.add_argument("--kelly", action="store_true", help="Enable Kelly position sizing")
    parser.add_argument("--bankroll", type=float, default=None, help="Kelly bankroll (USD)")
    args = parser.parse_args()

    if args.lane == "both":
        configs = [SPBracketConfig(), make_nasdaq_config()]
    else:
        configs = [_build_config(args.lane)]

    for c in configs:
        if args.kelly:
            c.kelly_sizing_enabled = True
        if args.bankroll:
            c.kelly_bankroll_usd = args.bankroll

    for c in configs:
        logger.info(
            f"[entry] lane={c.lane} series={c.series_ticker} feed={c.spx_symbol}/{c.futures_symbol} "
            f"entry=[{c.entry_range_low},{c.entry_range_high}] lag_threshold={c.lag_threshold} "
            f"kelly={c.kelly_sizing_enabled} hard_exit={c.hard_exit_enabled} "
            f"time_stop={c.time_stop_enabled}"
        )

    if len(configs) == 1:
        runner = SPBracketRunner(configs[0])
        return asyncio.run(_run_single(runner))
    orch = MultiLaneOrchestrator(configs)
    return asyncio.run(_run_orchestrator(orch))


if __name__ == "__main__":
    sys.exit(main())
