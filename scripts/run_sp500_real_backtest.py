#!/usr/bin/env python3
"""Real-data backtest entry point.

Replays the live signal evaluator + executor over actual historical
Kalshi candlestick data + Yahoo SPX 1-min bars. Caches per-event
snapshots under data/historical_cache/<lane>/ so repeat runs are fast.

Usage:
  python -m scripts.run_sp500_real_backtest                       # both lanes, last 30 events
  python -m scripts.run_sp500_real_backtest --lane sp500 --limit 50
  python -m scripts.run_sp500_real_backtest --lane ndx --limit 30 --no-cache
  python -m scripts.run_sp500_real_backtest --json out.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict

from src.sp500_bracket.config import SPBracketConfig, make_nasdaq_config
from src.sp500_bracket.real_backtest import run_real_backtest


async def _main(args: argparse.Namespace) -> int:
    if args.lane == "ndx":
        cfgs = [make_nasdaq_config()]
    elif args.lane == "sp500":
        cfgs = [SPBracketConfig()]
    else:
        cfgs = [SPBracketConfig(), make_nasdaq_config()]

    all_results: dict[str, dict] = {}
    for cfg in cfgs:
        results, summary = await run_real_backtest(
            cfg,
            events_limit=args.limit,
            use_cache=not args.no_cache,
        )
        all_results[cfg.lane] = {
            "summary": asdict(summary),
            "events": [asdict(r) for r in results],
        }
        print(
            f"[{cfg.lane}] events={summary.events_total} fired={summary.signals_fired} "
            f"locked={summary.brackets_locked} hard_exits={summary.hard_exits} "
            f"time_stops={summary.time_stops} settled={summary.settled} "
            f"win_rate={summary.win_rate} avg_pnl/contract={summary.avg_pnl_per_contract} "
            f"total_pnl/contract={summary.total_pnl_per_contract}"
        )
        if summary.per_hour_win_rate:
            hr = " ".join(
                f"{h}:{wr}({summary.per_hour_count.get(h,0)})"
                for h, wr in sorted(summary.per_hour_win_rate.items())
            )
            print(f"[{cfg.lane}] per-hour win-rate(count): {hr}")
        # Top 5 rejection reasons.
        top_rej = sorted(summary.rejection_histogram.items(), key=lambda kv: -kv[1])[:5]
        if top_rej:
            print(f"[{cfg.lane}] top rejections: " + ", ".join(f"{k}={v}" for k, v in top_rej))

    if args.json:
        with open(args.json, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"detailed → {args.json}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lane", choices=["sp500", "ndx", "both"], default="both")
    parser.add_argument("--limit", type=int, default=30, help="Max settled events to replay (newest first)")
    parser.add_argument("--no-cache", action="store_true", help="Re-fetch even if cached")
    parser.add_argument("--json", type=str, default=None)
    args = parser.parse_args()
    return asyncio.run(_main(args))


if __name__ == "__main__":
    sys.exit(main())
