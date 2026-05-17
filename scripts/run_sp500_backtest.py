#!/usr/bin/env python3
"""Backtest the S&P / Nasdaq bracket strategy over recent days.

Usage:
  python -m scripts.run_sp500_backtest                  # both lanes, 5d
  python -m scripts.run_sp500_backtest --lane sp500 --days 5
  python -m scripts.run_sp500_backtest --lane ndx --days 5 --json out.json

Output: per-window detail JSON + summary line printed to stdout.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict

from src.sp500_bracket.backtest import run_backtest
from src.sp500_bracket.config import SPBracketConfig, make_nasdaq_config


async def _main(args: argparse.Namespace) -> int:
    if args.lane == "ndx":
        cfgs = [make_nasdaq_config()]
    elif args.lane == "sp500":
        cfgs = [SPBracketConfig()]
    else:
        cfgs = [SPBracketConfig(), make_nasdaq_config()]

    all_results: dict[str, dict] = {}
    for cfg in cfgs:
        results, summary = await run_backtest(cfg, days=args.days)
        all_results[cfg.lane] = {
            "summary": asdict(summary),
            "windows": [asdict(r) for r in results],
        }
        print(
            f"[{cfg.lane}] windows={summary.windows} fired={summary.fired} "
            f"wins={summary.wins} losses={summary.losses} "
            f"win_rate={summary.win_rate} avg_pnl={summary.avg_pnl_per_fired_contract} "
            f"total_pnl/contract={summary.total_pnl_per_contract}"
        )
        if summary.per_hour_win_rate:
            hr_str = " ".join(f"{h}:{wr}" for h, wr in sorted(summary.per_hour_win_rate.items()))
            print(f"[{cfg.lane}] per-hour win rate: {hr_str}")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"wrote detailed results → {args.json}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lane", choices=["sp500", "ndx", "both"], default="both")
    parser.add_argument("--days", type=int, default=5)
    parser.add_argument("--json", type=str, default=None, help="Write detailed results JSON to this path")
    args = parser.parse_args()
    return asyncio.run(_main(args))


if __name__ == "__main__":
    sys.exit(main())
