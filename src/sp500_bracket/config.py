"""Typed config for the S&P / Nasdaq hourly bracket runner."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SPBracketConfig:
    # --- Lane identity (used for log paths + Nasdaq vs S&P selection) ---
    lane: str = "sp500"                  # "sp500" or "ndx"
    series_ticker: str = "KXINXU"        # Kalshi series
    kalshi_base_url: str = "https://api.elections.kalshi.com/trade-api/v2"

    # --- Upstream price feed ---
    spx_symbol: str = "^GSPC"            # primary cash index
    futures_symbol: str | None = "ES=F"  # 23-hour futures fallback
    futures_to_cash_ratio: float = 1.0   # scale for futures-to-cash mapping (approximate)
    feed_poll_seconds: float = 5.0
    feed_max_staleness_seconds: float = 30.0

    # --- Hourly window ---
    window_minutes: int = 60
    min_minutes_remaining_to_fire: float = 5.0

    # --- Entry gates ---
    min_asset_move_pct: float = 0.0008   # min SPX move from window open (fraction)
    entry_range_low: float = 0.30
    entry_range_high: float = 0.60
    lag_threshold: float = 0.015         # GBM fair − market ask must exceed this
    persistence_polls: int = 2
    max_bracket_cost: float = 0.99
    kalshi_fee_cap_per_contract: float = 0.035

    # --- Adaptive vol (rolling realised vol; overrides static) ---
    realized_vol_enabled: bool = True
    realized_vol_window_minutes: int = 390   # ~1 RTH day
    realized_vol_floor: float = 0.06         # 6 % annualised min
    realized_vol_ceiling: float = 0.80       # 80 % annualised max
    # Fallback if realized vol estimator unavailable.
    spx_annual_vol_pct: float = 0.16

    # --- Intraday seasonality (multiplies per-second vol) ---
    seasonality_enabled: bool = True

    # --- EMA trend + chop filter ---
    trend_filter_enabled: bool = True
    ema_alpha: float = 0.05
    ema_lag_seconds: float = 60.0

    chop_filter_enabled: bool = True
    chop_sample_interval_sec: int = 30
    chop_lookback_samples: int = 4

    # --- News / event blackouts ---
    news_blackouts_enabled: bool = True

    # --- Position sizing (paper mode) ---
    contracts_per_bracket: int = 5
    max_concurrent_brackets: int = 1
    max_brackets_per_window: int = 1

    # --- Kelly fractional sizing (overrides contracts_per_bracket when enabled) ---
    kelly_sizing_enabled: bool = False
    kelly_bankroll_usd: float = 1000.0
    kelly_fraction: float = 0.25         # 1/4 Kelly — conservative
    kelly_min_contracts: int = 1
    kelly_max_contracts: int = 25

    # --- Executor safety ---
    hard_exit_adverse_move_pct: float = 0.003   # 0.3% SPX adverse move
    hard_exit_enabled: bool = True
    time_stop_minutes_before_close: float = 2.0
    time_stop_enabled: bool = True
    phase2_arm_threshold_static: float = 0.45
    phase2_dynamic_arm_enabled: bool = True

    # --- Distributional portfolio (Edge 1) ---
    # Trade the full strike ladder by model-vs-market divergence, fractional
    # Kelly per strike, subject to gross-notional + per-strike caps.
    portfolio_enabled: bool = False
    portfolio_bankroll_usd: float = 1000.0
    portfolio_kelly_fraction: float = 0.25
    portfolio_min_edge: float = 0.02            # 2¢ per contract after fee
    portfolio_min_seconds_remaining: float = 300.0
    portfolio_max_contracts_per_strike: int = 25
    portfolio_max_strikes_per_window: int = 12
    portfolio_max_gross_notional: float = 250.0

    # --- Logging ---
    signal_event_log: str = "logs/sp_signal_events.jsonl"
    evaluation_log: str = "logs/sp_signal_evaluations.jsonl"
    bracket_log: str = "logs/sp_bracket_trades.jsonl"
    ladder_arb_log: str = "logs/sp_ladder_arb.jsonl"
    portfolio_log: str = "logs/sp_portfolio.jsonl"
    daily_summary_path: str = "data/sp_bracket_daily_summary.json"

    # --- NYSE trading hours (ET minutes-of-day) ---
    rth_open_minutes: int = 9 * 60 + 30
    rth_close_minutes: int = 16 * 60


def make_nasdaq_config() -> SPBracketConfig:
    """Preset for the Nasdaq-100 lane."""
    cfg = SPBracketConfig(
        lane="ndx",
        series_ticker="KXNASDAQ100U",
        spx_symbol="^NDX",
        futures_symbol="NQ=F",
        # NDX is roughly 4x more volatile in absolute points than SPX; vol pct similar.
        spx_annual_vol_pct=0.20,
        signal_event_log="logs/ndx_signal_events.jsonl",
        evaluation_log="logs/ndx_signal_evaluations.jsonl",
        bracket_log="logs/ndx_bracket_trades.jsonl",
        ladder_arb_log="logs/ndx_ladder_arb.jsonl",
        portfolio_log="logs/ndx_portfolio.jsonl",
        daily_summary_path="data/ndx_bracket_daily_summary.json",
    )
    return cfg
