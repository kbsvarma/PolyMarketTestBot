"""Backtest harness — replays the signal stack over historical 1-min bars.

Loads Yahoo 1-min OHLC for the past N days, splits into hourly windows
matching Kalshi KXINXU resolution boundaries (10:00, 11:00, ... 16:00 ET),
and simulates the bot tick-by-tick.

Limitations:
  - Kalshi historical orderbook is not available via public API. We
    approximate strike YES/NO prices using the GBM model (same one the
    bot uses in production), so backtest PnL is a model-vs-realized
    comparison rather than a true market-fill replay. Use this for gate
    calibration (which signals would have fired? which directions were
    right?), not for absolute PnL estimates.
  - Settlement uses Yahoo's reported 1-min close at the top of each hour.
  - No Phase 2 lock simulation — we report Phase 1 directional accuracy
    and full-window PnL assuming bracket-locks at GBM-implied opposite
    prices.

For a true execution backtest you'd need recorded Kalshi orderbook depth,
which would require a separate market-data recorder running for weeks.
"""
from __future__ import annotations

import asyncio
import json
import math
import statistics
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone, timedelta
from typing import Sequence
from zoneinfo import ZoneInfo

import httpx

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging
    logger = logging.getLogger(__name__)

from src.lag_signal import _estimate_fair_p_up
from src.sp500_bracket.config import SPBracketConfig
from src.sp500_bracket.news_calendar import in_blackout
from src.sp500_bracket.seasonality import hourly_vol_multiplier


_NY = ZoneInfo("America/New_York")


@dataclass
class Bar:
    epoch: int
    close: float


@dataclass
class WindowResult:
    window_open_epoch: int
    window_close_epoch: int
    spx_open: float
    spx_close: float
    asset_move_pct: float
    fired: bool
    side: str | None = None
    fair_p_up_at_signal: float = 0.0
    signal_epoch: int = 0
    spx_at_signal: float = 0.0
    floor_strike: float = 0.0
    implied_p1_price: float = 0.0
    implied_p2_price: float = 0.0
    realized_p1_payoff: float = 0.0
    realized_p2_payoff: float = 0.0
    bracket_pnl_per_contract: float = 0.0
    blackout: str = ""


@dataclass
class BacktestSummary:
    cfg_lane: str
    windows: int
    fired: int
    wins: int
    losses: int
    win_rate: float
    avg_pnl_per_fired_contract: float
    median_pnl_per_fired_contract: float
    total_pnl_per_contract: float
    per_hour_win_rate: dict[str, float]
    rejection_reasons: dict[str, int]


async def fetch_bars(symbol: str, days: int = 30) -> list[Bar]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    async with httpx.AsyncClient(timeout=20.0, headers={"User-Agent": "SPBracketBot/1.0"}) as c:
        # Yahoo cap: 5d for 1m, 60d for 5m, etc. Use 1m + iterate via range.
        all_bars: list[Bar] = []
        ranges = ["5d", "10d", "30d"]
        for r in ranges[:1 if days <= 5 else (2 if days <= 10 else 3)]:
            res = await c.get(url, params={"interval": "1m", "range": r})
            res.raise_for_status()
            payload = res.json()
            result = (payload.get("chart") or {}).get("result") or []
            if not result:
                continue
            ts = result[0].get("timestamp") or []
            closes = ((result[0].get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
            for t, c_ in zip(ts, closes):
                if c_ is not None and c_ > 0:
                    all_bars.append(Bar(int(t), float(c_)))
            if len(all_bars) > 0:
                break  # 5d range usually contains all data we need
    # Dedupe by ts.
    seen: set[int] = set()
    deduped: list[Bar] = []
    for b in all_bars:
        if b.epoch not in seen:
            seen.add(b.epoch)
            deduped.append(b)
    deduped.sort(key=lambda b: b.epoch)
    return deduped


def split_into_hourly_windows(bars: list[Bar]) -> list[list[Bar]]:
    """Group bars into RTH hourly windows ending at top of hour ET (10:00-16:00)."""
    windows: dict[int, list[Bar]] = {}
    for b in bars:
        dt = datetime.fromtimestamp(b.epoch, tz=_NY)
        if dt.weekday() >= 5:
            continue
        if dt.hour < 9 or dt.hour > 16 or (dt.hour == 9 and dt.minute < 30):
            continue
        # Window ending at next top of hour. e.g. 09:35 → 10:00, 10:25 → 11:00.
        close_hour = dt.hour + 1 if dt.minute > 0 else dt.hour
        if close_hour > 16:
            continue
        close_dt = dt.replace(hour=close_hour, minute=0, second=0, microsecond=0)
        key = int(close_dt.timestamp())
        windows.setdefault(key, []).append(b)
    return [windows[k] for k in sorted(windows.keys()) if len(windows[k]) >= 5]


def compute_realized_vol_per_sec(bars: list[Bar], window_minutes: int = 390) -> float:
    if len(bars) < 6:
        return 0.16 / math.sqrt(252 * 6.5 * 3600)
    closes = [b.close for b in bars[-window_minutes:]]
    rets = []
    for i in range(1, len(closes)):
        if closes[i - 1] > 0 and closes[i] > 0:
            rets.append(math.log(closes[i] / closes[i - 1]))
    if len(rets) < 5:
        return 0.16 / math.sqrt(252 * 6.5 * 3600)
    sd = statistics.pstdev(rets)
    annual = sd * math.sqrt(252 * 6.5 * 60)
    return max(0.06, min(0.80, annual)) / math.sqrt(252 * 6.5 * 3600)


def simulate_window(
    window_bars: list[Bar],
    cfg: SPBracketConfig,
    *,
    per_second_vol: float,
    floor_strike_spacing: float = 25.0,
) -> WindowResult:
    if not window_bars:
        return WindowResult(0, 0, 0, 0, 0, fired=False)
    spx_open = window_bars[0].close
    spx_close = window_bars[-1].close
    window_close_epoch = window_bars[-1].epoch
    window_open_epoch = window_bars[0].epoch
    asset_move = (spx_close - spx_open) / spx_open if spx_open else 0.0

    result = WindowResult(
        window_open_epoch=window_open_epoch,
        window_close_epoch=window_close_epoch,
        spx_open=spx_open,
        spx_close=spx_close,
        asset_move_pct=asset_move,
        fired=False,
    )

    fired_side: str | None = None
    fired_at: int = 0
    fired_spx: float = 0.0
    fired_floor: float = 0.0
    fired_fair: float = 0.0
    fired_p1_price: float = 0.0
    fired_p2_price: float = 0.0

    for b in window_bars[1:]:
        mins_left = (window_close_epoch - b.epoch) / 60.0
        if mins_left < cfg.min_minutes_remaining_to_fire:
            continue
        if cfg.news_blackouts_enabled and in_blackout(b.epoch):
            ev = in_blackout(b.epoch)
            if ev is not None:
                result.blackout = ev.name
            continue
        move_pct = (b.close - spx_open) / spx_open if spx_open else 0.0
        if abs(move_pct) < cfg.min_asset_move_pct:
            continue
        # Compute the ATM strike for this SPX (round to nearest 25).
        floor = round(b.close / floor_strike_spacing) * floor_strike_spacing
        time_rem = max(window_close_epoch - b.epoch, 1.0)
        # Apply seasonality.
        if cfg.seasonality_enabled:
            mult = hourly_vol_multiplier(b.epoch)
        else:
            mult = 1.0
        fair_p_up = _estimate_fair_p_up(
            chainlink_price=b.close,
            start_price=floor,
            time_remaining_seconds=time_rem,
            realized_vol_per_second=per_second_vol * mult,
        )
        # Implied "market" YES ask (with a slippage skim — assume bot pays ~1¢
        # over the model fair value, simulating taker fill).
        implied_yes = max(0.01, min(0.99, fair_p_up + 0.01))
        implied_no = max(0.01, min(0.99, (1.0 - fair_p_up) + 0.01))

        if b.close >= floor:
            side = "BUY_YES"
            market_ask = implied_yes
            fair_p_side = fair_p_up
        else:
            side = "BUY_NO"
            market_ask = implied_no
            fair_p_side = 1.0 - fair_p_up

        if not (cfg.entry_range_low <= market_ask <= cfg.entry_range_high):
            continue
        lag_gap = fair_p_side - market_ask
        if lag_gap < cfg.lag_threshold:
            continue
        # Bracket cost gate.
        cost = implied_yes + implied_no + 2 * cfg.kalshi_fee_cap_per_contract
        if cost > cfg.max_bracket_cost:
            continue
        # Fire (no persistence in backtest — already filtering aggressively).
        fired_side = side
        fired_at = b.epoch
        fired_spx = b.close
        fired_floor = floor
        fired_fair = fair_p_up
        fired_p1_price = market_ask
        fired_p2_price = implied_no if side == "BUY_YES" else implied_yes
        break

    if fired_side is None:
        return result
    result.fired = True
    result.side = fired_side
    result.fair_p_up_at_signal = fired_fair
    result.signal_epoch = fired_at
    result.spx_at_signal = fired_spx
    result.floor_strike = fired_floor
    result.implied_p1_price = fired_p1_price
    result.implied_p2_price = fired_p2_price

    yes_payoff = 1.0 if spx_close >= fired_floor else 0.0
    no_payoff = 1.0 - yes_payoff
    if fired_side == "BUY_YES":
        p1 = yes_payoff - fired_p1_price
        p2 = no_payoff - fired_p2_price
    else:
        p1 = no_payoff - fired_p1_price
        p2 = yes_payoff - fired_p2_price
    fees = 2 * cfg.kalshi_fee_cap_per_contract
    result.realized_p1_payoff = round(p1, 4)
    result.realized_p2_payoff = round(p2, 4)
    result.bracket_pnl_per_contract = round(p1 + p2 - fees, 4)
    return result


def summarise(results: Sequence[WindowResult], cfg: SPBracketConfig) -> BacktestSummary:
    fired = [r for r in results if r.fired]
    wins = sum(1 for r in fired if r.bracket_pnl_per_contract > 0)
    losses = len(fired) - wins
    total = sum(r.bracket_pnl_per_contract for r in fired)
    pnls = [r.bracket_pnl_per_contract for r in fired]
    avg = total / len(fired) if fired else 0.0
    med = statistics.median(pnls) if pnls else 0.0
    # Per-hour breakdown (window close hour, ET).
    per_hour: dict[str, list[float]] = {}
    for r in fired:
        dt = datetime.fromtimestamp(r.window_close_epoch, tz=_NY)
        key = f"{dt.hour:02d}:00"
        per_hour.setdefault(key, []).append(r.bracket_pnl_per_contract)
    per_hour_wr = {
        k: round(sum(1 for v in vs if v > 0) / len(vs), 3) for k, vs in per_hour.items()
    }
    return BacktestSummary(
        cfg_lane=cfg.lane,
        windows=len(results),
        fired=len(fired),
        wins=wins,
        losses=losses,
        win_rate=round(wins / len(fired), 3) if fired else 0.0,
        avg_pnl_per_fired_contract=round(avg, 4),
        median_pnl_per_fired_contract=round(med, 4),
        total_pnl_per_contract=round(total, 4),
        per_hour_win_rate=per_hour_wr,
        rejection_reasons={},
    )


async def run_backtest(cfg: SPBracketConfig, days: int = 5) -> tuple[list[WindowResult], BacktestSummary]:
    logger.info(f"[backtest:{cfg.lane}] fetching {days}d of 1-min bars for {cfg.spx_symbol}")
    bars = await fetch_bars(cfg.spx_symbol, days=days)
    logger.info(f"[backtest:{cfg.lane}] {len(bars)} bars loaded")
    if not bars:
        return [], summarise([], cfg)
    per_sec_vol = compute_realized_vol_per_sec(bars)
    logger.info(f"[backtest:{cfg.lane}] realised vol per sec = {per_sec_vol:.8f}")
    windows = split_into_hourly_windows(bars)
    logger.info(f"[backtest:{cfg.lane}] {len(windows)} windows to simulate")
    results = [simulate_window(w, cfg, per_second_vol=per_sec_vol) for w in windows]
    summary = summarise(results, cfg)
    return results, summary
