#!/usr/bin/env python3
"""Distributional-portfolio backtest.

Replays the portfolio strategy across recent settled Kalshi events and
optionally compares to the single-ATM bracket strategy on the same
events (same data, same gates, same vol estimator).

Usage:
  python -m scripts.run_sp500_portfolio_backtest --lane sp500 --limit 30
  python -m scripts.run_sp500_portfolio_backtest --lane both --limit 50 --json out.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict

from src.sp500_bracket.config import SPBracketConfig, make_nasdaq_config
from src.sp500_bracket.portfolio_backtest import run_portfolio_backtest


async def _main(args: argparse.Namespace) -> int:
    if args.lane == "ndx":
        cfgs = [make_nasdaq_config()]
    elif args.lane == "sp500":
        cfgs = [SPBracketConfig()]
    else:
        cfgs = [SPBracketConfig(), make_nasdaq_config()]

    out: dict[str, dict] = {}
    for cfg in cfgs:
        # Apply overrides from CLI.
        if args.bankroll:
            cfg.portfolio_bankroll_usd = args.bankroll
        if args.kelly_frac:
            cfg.portfolio_kelly_fraction = args.kelly_frac
        if args.min_edge:
            cfg.portfolio_min_edge = args.min_edge

        events, summary, comparison = await run_portfolio_backtest(
            cfg, events_limit=args.limit, use_cache=not args.no_cache,
            include_bracket_comparison=not args.no_compare,
        )
        out[cfg.lane] = {
            "summary": asdict(summary),
            "events": [asdict(e) for e in events],
            "comparison": [asdict(c) for c in comparison],
        }
        print(
            f"[{cfg.lane}] events={summary.events_total} "
            f"with_position={summary.events_with_position} "
            f"positions={summary.positions_total} contracts={summary.contracts_total} "
            f"gross=${summary.gross_notional_total} pnl=${summary.pnl_total} "
            f"pnl/contract={summary.pnl_per_contract_avg} win={summary.win_rate} "
            f"avg_edge={summary.avg_edge_captured}"
        )
        if summary.per_hour_pnl:
            hr = " ".join(f"{h}:{v}" for h, v in sorted(summary.per_hour_pnl.items()))
            print(f"[{cfg.lane}] per-hour avg PnL: {hr}")
        if comparison:
            br_total = round(sum(c.bracket_pnl for c in comparison), 4)
            pf_total = round(sum(c.portfolio_pnl for c in comparison), 4)
            pf_gross = round(sum(c.portfolio_gross for c in comparison), 4)
            print(f"[{cfg.lane}] vs bracket: bracket_pnl=${br_total} portfolio_pnl=${pf_total} "
                  f"portfolio_gross=${pf_gross}")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"detailed → {args.json}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lane", choices=["sp500", "ndx", "both"], default="both")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--bankroll", type=float, default=None)
    parser.add_argument("--kelly-frac", type=float, default=None)
    parser.add_argument("--min-edge", type=float, default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--no-compare", action="store_true")
    parser.add_argument("--json", type=str, default=None)
    args = parser.parse_args()
    return asyncio.run(_main(args))


if __name__ == "__main__":
    sys.exit(main())
