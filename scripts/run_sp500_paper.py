#!/usr/bin/env python3
"""Entry point — runs S&P 500 hourly bracket paper-mode bot.

Usage:
  python -m scripts.run_sp500_paper

Logs:
  logs/sp_signal_events.jsonl       — fired signals
  logs/sp_signal_evaluations.jsonl  — every poll-cycle gate evaluation
  logs/sp_bracket_trades.jsonl      — Phase 1/2 fills + settlements
  data/sp_bracket_daily_summary.json — rolling daily PnL summary
"""
from __future__ import annotations

import asyncio
import signal as signal_mod
import sys

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

from src.sp500_bracket.config import SPBracketConfig
from src.sp500_bracket.runner import SPBracketRunner


async def _main() -> int:
    cfg = SPBracketConfig()
    runner = SPBracketRunner(cfg)

    loop = asyncio.get_event_loop()
    for sig in (signal_mod.SIGINT, signal_mod.SIGTERM):
        try:
            loop.add_signal_handler(sig, lambda: asyncio.create_task(runner.close()))
        except NotImplementedError:
            pass

    logger.info(
        f"[sp500-paper] starting series={cfg.series_ticker} "
        f"poll={cfg.feed_poll_seconds}s entry=[{cfg.entry_range_low},{cfg.entry_range_high}] "
        f"lag_threshold={cfg.lag_threshold} contracts={cfg.contracts_per_bracket}"
    )
    try:
        await runner.run()
    finally:
        await runner.close()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(_main()))
