#!/usr/bin/env python3
"""Live market-data recorder for S&P / Nasdaq Kalshi hourly markets.

Polls public endpoints (no auth) and writes daily JSONL with:
  - upstream prices (cash + futures)
  - top-of-book for every strike
  - full orderbook depth for ATM ± N strikes
  - all trades on ATM-neighbour strikes
  - settlement results when an event closes

Run alongside the live bot. Designed to be idempotent and crash-safe;
just supervise via systemd / screen.

Usage:
  python -m scripts.run_sp500_recorder                # both lanes
  python -m scripts.run_sp500_recorder --lane sp500
  python -m scripts.run_sp500_recorder --lane ndx
  python -m scripts.run_sp500_recorder --interval 5   # 5s poll instead of 3s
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
from src.sp500_bracket.recorder import (
    MarketDataRecorder,
    MultiLaneRecorderOrchestrator,
    make_recorder_config_for_lane,
)


async def _main(args: argparse.Namespace) -> int:
    if args.lane == "ndx":
        bot_cfgs = [make_nasdaq_config()]
    elif args.lane == "sp500":
        bot_cfgs = [SPBracketConfig()]
    else:
        bot_cfgs = [SPBracketConfig(), make_nasdaq_config()]

    recorders: list[MarketDataRecorder] = []
    for bc in bot_cfgs:
        rc = make_recorder_config_for_lane(bc, output_dir=args.output_dir)
        rc.poll_interval_sec = args.interval
        rc.atm_neighbours = args.neighbours
        recorders.append(MarketDataRecorder(rc))
        logger.info(
            f"[recorder] lane={rc.lane} series={rc.series_ticker} symbol={rc.spx_symbol} "
            f"interval={rc.poll_interval_sec}s atm_neighbours={rc.atm_neighbours} "
            f"output_dir={rc.output_dir}"
        )

    orch = MultiLaneRecorderOrchestrator(recorders)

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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lane", choices=["sp500", "ndx", "both"], default="both")
    parser.add_argument("--interval", type=float, default=3.0, help="Poll interval seconds")
    parser.add_argument("--neighbours", type=int, default=4, help="ATM ± N strikes for depth+trades")
    parser.add_argument("--output-dir", type=str, default="data/recorder")
    args = parser.parse_args()
    return asyncio.run(_main(args))


if __name__ == "__main__":
    sys.exit(main())
