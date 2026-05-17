"""Typed config for the S&P 500 hourly bracket runner."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SPBracketConfig:
    # --- Kalshi market ---
    series_ticker: str = "KXINXU"
    kalshi_base_url: str = "https://api.elections.kalshi.com/trade-api/v2"

    # --- Upstream price feed (Yahoo Finance ^GSPC, free, no auth) ---
    spx_symbol: str = "^GSPC"
    feed_poll_seconds: float = 5.0
    feed_max_staleness_seconds: float = 30.0

    # --- Hourly window ---
    # KXINXU events resolve at top of each hour during NYSE RTH (10:00-16:00 ET).
    window_minutes: int = 60
    # Don't fire signals in last N minutes (gamma too sharp, exits unreliable).
    min_minutes_remaining_to_fire: float = 5.0

    # --- Entry gates ---
    # Minimum SPX move from window open before signal can fire (fraction, e.g. 0.0008 = 0.08%).
    min_asset_move_pct: float = 0.0008
    # Momentum side YES ask must be in this band to enter (cents).
    entry_range_low: float = 0.30
    entry_range_high: float = 0.60
    # GBM lag gap: how much fair_p_up must exceed market price by (cents).
    lag_threshold: float = 0.015
    # Persistence: signal must fire on N consecutive polls to confirm.
    persistence_polls: int = 2
    # Cooldown: same side can't re-fire same window.

    # --- Bracket math gate ---
    # Reject signal if combined cost (incl. fees) would exceed this.
    max_bracket_cost: float = 0.99
    # Kalshi fee model: 0.07 * yes_price * no_price per contract (~quadratic).
    # Approximate as flat per-contract penalty for early calc.
    kalshi_fee_cap_per_contract: float = 0.035

    # --- Realized volatility for GBM ---
    # SPX annualized vol (~16% typical) → per-second.
    # 252 trading days * 6.5 hours * 3600 sec ≈ 5.9M sec/year.
    spx_annual_vol_pct: float = 0.16

    # --- Position sizing (paper mode) ---
    contracts_per_bracket: int = 5
    max_concurrent_brackets: int = 1
    max_brackets_per_window: int = 1

    # --- Logging ---
    signal_event_log: str = "logs/sp_signal_events.jsonl"
    evaluation_log: str = "logs/sp_signal_evaluations.jsonl"
    bracket_log: str = "logs/sp_bracket_trades.jsonl"
    daily_summary_path: str = "data/sp_bracket_daily_summary.json"

    # --- NYSE trading hours (ET, naive) ---
    rth_open_minutes: int = 9 * 60 + 30   # 09:30
    rth_close_minutes: int = 16 * 60      # 16:00
