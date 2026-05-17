"""S&P 500 / Nasdaq hourly bracket signal evaluator (extended quant gates).

Gate stack (all must pass):
  1.  Time gate          (min minutes remaining)
  2.  News blackout      (FOMC / CPI / NFP / PPI ± buffer)
  3.  Asset move         (SPX moved enough from window open)
  4.  Entry price range  (momentum side ask in band)
  5.  EMA trend          (short EMA slope matches direction)
  6.  Chop filter        (recent samples agree in direction)
  7.  GBM lag gap        (vol-aware, seasonality-adjusted, realised-vol-driven)
  8.  Bracket math       (worst-case combined cost ≤ cap)
  9.  Cooldown           (same side hasn't already fired)
  10. Persistence        (signal fires on N consecutive polls)

Each gate emits a code so the evaluation log shows exactly why a candidate
did or didn't fire — invaluable for calibration.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Literal

from src.lag_signal import _estimate_fair_p_up
from src.sp500_bracket.config import SPBracketConfig
from src.sp500_bracket.news_calendar import in_blackout
from src.sp500_bracket.seasonality import (
    hourly_vol_multiplier,
    vol_remaining_until_window_close,
)
from src.sp500_bracket.trend_filter import ChopFilter, EMATrendFilter
from src.sp500_bracket.types import Strike

Side = Literal["BUY_YES", "BUY_NO"]


@dataclass
class WindowState:
    window_open_epoch: int
    window_close_epoch: int
    spx_open: float
    fired_sides: set[str] = field(default_factory=set)
    pending_side: str = ""
    pending_count: int = 0

    def minutes_remaining(self, now_epoch: float) -> float:
        return max(0.0, (self.window_close_epoch - now_epoch) / 60.0)


@dataclass
class SignalEvent:
    fired: bool
    reason: str
    side: Side | None = None
    strike: Strike | None = None
    spx: float = 0.0
    spx_open: float = 0.0
    yes_ask: float = 0.0
    no_ask: float = 0.0
    fair_p_up: float = 0.0
    lag_gap: float = 0.0
    bracket_cost: float = 0.0
    minutes_remaining: float = 0.0
    asset_move_pct: float = 0.0
    per_second_vol: float = 0.0
    seasonality_mult: float = 1.0
    chop_score: float = 0.0
    ema_slope_sign: int = 0
    fired_at_epoch: float = 0.0
    blackout_event: str = ""


class SPSignalEvaluator:
    def __init__(self, cfg: SPBracketConfig, per_second_vol: float | None = None):
        self.cfg = cfg
        self._state: WindowState | None = None
        # Default per-second vol from the static config; runner will override
        # each tick if RealizedVolEstimator is enabled.
        seconds_per_year = 252.0 * 6.5 * 3600.0
        self._fallback_per_sec_vol = cfg.spx_annual_vol_pct / math.sqrt(seconds_per_year)
        self._per_second_vol = per_second_vol if per_second_vol is not None else self._fallback_per_sec_vol

        self._chop: ChopFilter | None = (
            ChopFilter(cfg.chop_sample_interval_sec, cfg.chop_lookback_samples)
            if cfg.chop_filter_enabled else None
        )
        self._ema: EMATrendFilter | None = (
            EMATrendFilter(alpha=cfg.ema_alpha, lag_seconds=cfg.ema_lag_seconds)
            if cfg.trend_filter_enabled else None
        )

    # ---- window lifecycle ----

    def on_window_open(self, window_open_epoch: int, window_close_epoch: int, spx_open: float) -> None:
        self._state = WindowState(
            window_open_epoch=window_open_epoch,
            window_close_epoch=window_close_epoch,
            spx_open=spx_open,
        )
        if self._chop:
            self._chop.reset()
            self._chop.record(spx_open, window_open_epoch)
        if self._ema:
            self._ema.reset()
            self._ema.update(spx_open, window_open_epoch)

    def update_per_second_vol(self, per_second_vol: float) -> None:
        if per_second_vol > 0:
            self._per_second_vol = per_second_vol

    def observe_price(self, spx_now: float, now_epoch: float) -> None:
        """Caller invokes every poll so chop/EMA filters stay current."""
        if self._chop:
            self._chop.record(spx_now, now_epoch)
        if self._ema:
            self._ema.update(spx_now, now_epoch)

    def current_state(self) -> WindowState | None:
        return self._state

    # ---- main eval ----

    def evaluate(self, spx_now: float, strike: Strike, now_epoch: float | None = None) -> SignalEvent:
        now_epoch = now_epoch if now_epoch is not None else time.time()
        cfg = self.cfg
        state = self._state

        ev = SignalEvent(fired=False, reason="", spx=spx_now)
        if state is None:
            ev.reason = "NO_WINDOW_STATE"
            return ev

        # Feed observation gates first (so they're tracked even on rejection paths).
        self.observe_price(spx_now, now_epoch)

        ev.spx_open = state.spx_open
        ev.yes_ask = strike.yes_ask
        ev.no_ask = strike.no_ask
        ev.strike = strike
        ev.per_second_vol = self._per_second_vol

        # --- 1. Time gate ---
        mins_left = state.minutes_remaining(now_epoch)
        ev.minutes_remaining = mins_left
        if mins_left < cfg.min_minutes_remaining_to_fire:
            ev.reason = "TIME_GATE_FAIL"
            return ev

        # --- 2. News blackout ---
        if cfg.news_blackouts_enabled:
            bl = in_blackout(now_epoch)
            if bl is not None:
                ev.blackout_event = bl.name
                ev.reason = f"NEWS_BLACKOUT_{bl.name}"
                return ev

        # --- 3. Asset move ---
        if state.spx_open <= 0:
            ev.reason = "BAD_OPEN_PRICE"
            return ev
        move_pct = (spx_now - state.spx_open) / state.spx_open
        ev.asset_move_pct = move_pct
        if abs(move_pct) < cfg.min_asset_move_pct:
            ev.reason = "ASSET_MOVE_INSUFFICIENT"
            return ev

        # Determine momentum side (defined by SPX vs strike floor).
        if spx_now >= strike.floor_strike:
            side: Side = "BUY_YES"
            market_ask = strike.yes_ask
        else:
            side = "BUY_NO"
            market_ask = strike.no_ask
        ev.side = side

        # --- 4. Entry price range ---
        if market_ask <= 0:
            ev.reason = "NO_QUOTE"
            return ev
        if not (cfg.entry_range_low <= market_ask <= cfg.entry_range_high):
            ev.reason = "PRICE_RANGE_FAIL"
            return ev

        # --- 5. EMA trend ---
        if self._ema is not None:
            slope = self._ema.slope_sign(now_epoch)
            ev.ema_slope_sign = slope
            need = 1 if side == "BUY_YES" else -1
            if slope != 0 and slope != need:
                ev.reason = "EMA_TREND_CONTRA"
                return ev

        # --- 6. Chop filter ---
        if self._chop is not None:
            need = 1 if side == "BUY_YES" else -1
            ev.chop_score = self._chop.directional_score()
            if not self._chop.is_directional(need):
                ev.reason = "CHOP_FILTER_FAIL"
                return ev

        # --- 7. GBM lag gap (vol-aware, seasonality-adjusted) ---
        # Compute effective vol*sqrt(T) using seasonality-weighted remaining time.
        if cfg.seasonality_enabled:
            mult = hourly_vol_multiplier(now_epoch)
            ev.seasonality_mult = mult
            effective_sigma_sqrtT = vol_remaining_until_window_close(
                per_second_vol=self._per_second_vol,
                now_epoch=now_epoch,
                window_close_epoch=state.window_close_epoch,
            )
            # Convert back to a per-second vol matched against time_remaining
            # so we reuse _estimate_fair_p_up cleanly.
            time_remaining_sec = max(state.window_close_epoch - now_epoch, 1.0)
            effective_per_sec = effective_sigma_sqrtT / math.sqrt(time_remaining_sec)
        else:
            effective_per_sec = self._per_second_vol
            time_remaining_sec = max(state.window_close_epoch - now_epoch, 1.0)

        fair_p_up = _estimate_fair_p_up(
            chainlink_price=spx_now,
            start_price=strike.floor_strike,
            time_remaining_seconds=time_remaining_sec,
            realized_vol_per_second=effective_per_sec,
        )
        ev.fair_p_up = fair_p_up
        fair_p_side = fair_p_up if side == "BUY_YES" else (1.0 - fair_p_up)

        lag_gap = fair_p_side - market_ask
        ev.lag_gap = lag_gap
        if lag_gap < cfg.lag_threshold:
            ev.reason = "LAG_GAP_INSUFFICIENT"
            return ev

        # --- 8. Bracket math ---
        if strike.no_ask <= 0 or strike.yes_ask <= 0:
            ev.reason = "INCOMPLETE_QUOTE_PAIR"
            return ev
        bracket_cost = (
            strike.yes_ask + strike.no_ask
            + 2.0 * cfg.kalshi_fee_cap_per_contract
        )
        ev.bracket_cost = bracket_cost
        if bracket_cost > cfg.max_bracket_cost:
            ev.reason = "BRACKET_COST_TOO_HIGH"
            return ev

        # --- 9. Cooldown ---
        if side in state.fired_sides:
            ev.reason = "ALREADY_FIRED_THIS_WINDOW"
            return ev

        # --- 10. Persistence ---
        if state.pending_side != side:
            state.pending_side = side
            state.pending_count = 1
        else:
            state.pending_count += 1
        if state.pending_count < cfg.persistence_polls:
            ev.reason = "PERSISTENCE_PENDING"
            return ev

        # --- fire ---
        state.fired_sides.add(side)
        state.pending_side = ""
        state.pending_count = 0
        ev.fired = True
        ev.reason = "SIGNAL_FIRED"
        ev.fired_at_epoch = now_epoch
        return ev
