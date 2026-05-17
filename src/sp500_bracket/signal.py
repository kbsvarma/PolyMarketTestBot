"""S&P 500 hourly bracket signal evaluator.

Mirrors the gate stack from src/crypto_direction_signal.py but adapted for the
60-minute KXINXU hourly window and SPX upstream price.

Signal logic (all gates must pass):
  1. Time gate:     >= min_minutes_remaining_to_fire minutes left in window
  2. Asset move:    SPX has moved >= min_asset_move_pct from window open
  3. Price range:   ATM strike YES ask in [entry_range_low, entry_range_high]
  4. Lag gap:       GBM-implied P(close >= strike) - market YES ask >= lag_threshold
  5. Bracket math:  YES_ask + NO_ask + fees <= max_bracket_cost
  6. Persistence:   same side fires on N consecutive polls
  7. Cooldown:      same side hasn't already fired this window

A signal emits SignalEvent with side (BUY_YES or BUY_NO on the ATM strike).
This module places no orders.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Literal

from src.lag_signal import _estimate_fair_p_up
from src.sp500_bracket.config import SPBracketConfig
from src.sp500_bracket.types import Strike


Side = Literal["BUY_YES", "BUY_NO"]


# ---- per-window state ----

@dataclass
class WindowState:
    window_open_epoch: int        # top-of-hour epoch when window started
    window_close_epoch: int       # resolution epoch
    spx_open: float               # SPX print at (or near) window open
    fired_sides: set[str] = field(default_factory=set)
    pending_side: str = ""
    pending_count: int = 0

    def minutes_remaining(self, now_epoch: float) -> float:
        return max(0.0, (self.window_close_epoch - now_epoch) / 60.0)


# ---- signal output ----

@dataclass
class SignalEvent:
    fired: bool
    reason: str
    side: Side | None = None        # BUY_YES or BUY_NO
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
    fired_at_epoch: float = 0.0


# ---- evaluator ----

class SPSignalEvaluator:
    def __init__(self, cfg: SPBracketConfig):
        self.cfg = cfg
        self._state: WindowState | None = None
        seconds_per_year = 252.0 * 6.5 * 3600.0   # RTH-only year
        self._vol_per_second = cfg.spx_annual_vol_pct / math.sqrt(seconds_per_year)

    # ---- window lifecycle ----

    def on_window_open(self, window_open_epoch: int, window_close_epoch: int, spx_open: float) -> None:
        self._state = WindowState(
            window_open_epoch=window_open_epoch,
            window_close_epoch=window_close_epoch,
            spx_open=spx_open,
        )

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

        ev.spx_open = state.spx_open
        ev.yes_ask = strike.yes_ask
        ev.no_ask = strike.no_ask
        ev.strike = strike

        # --- 1. Time gate ---
        mins_left = state.minutes_remaining(now_epoch)
        ev.minutes_remaining = mins_left
        if mins_left < cfg.min_minutes_remaining_to_fire:
            ev.reason = "TIME_GATE_FAIL"
            return ev

        # --- 2. Asset move ---
        if state.spx_open <= 0:
            ev.reason = "BAD_OPEN_PRICE"
            return ev
        move_pct = (spx_now - state.spx_open) / state.spx_open
        ev.asset_move_pct = move_pct
        if abs(move_pct) < cfg.min_asset_move_pct:
            ev.reason = "ASSET_MOVE_INSUFFICIENT"
            return ev

        # --- 4. GBM lag gap ---
        # P(close >= strike.floor_strike) given current SPX and time left.
        time_remaining_sec = state.window_close_epoch - now_epoch
        fair_p_up = _estimate_fair_p_up(
            chainlink_price=spx_now,
            start_price=strike.floor_strike,
            time_remaining_seconds=time_remaining_sec,
            realized_vol_per_second=self._vol_per_second,
        )
        ev.fair_p_up = fair_p_up

        # Determine momentum side: if SPX > strike, momentum is up → BUY_YES.
        # Otherwise → BUY_NO.
        if spx_now >= strike.floor_strike:
            side: Side = "BUY_YES"
            market_ask = strike.yes_ask
            fair_p_side = fair_p_up
        else:
            side = "BUY_NO"
            market_ask = strike.no_ask
            fair_p_side = 1.0 - fair_p_up

        ev.side = side
        # --- 3. Entry price range ---
        if market_ask <= 0:
            ev.reason = "NO_QUOTE"
            return ev
        if not (cfg.entry_range_low <= market_ask <= cfg.entry_range_high):
            ev.reason = "PRICE_RANGE_FAIL"
            return ev

        lag_gap = fair_p_side - market_ask
        ev.lag_gap = lag_gap
        if lag_gap < cfg.lag_threshold:
            ev.reason = "LAG_GAP_INSUFFICIENT"
            return ev

        # --- 5. Bracket math ---
        # Worst case: buy momentum YES at yes_ask, then later buy opposite NO at no_ask.
        if strike.no_ask <= 0:
            ev.reason = "NO_OPPOSITE_QUOTE"
            return ev
        # Approximate Kalshi fee impact: cap per contract (conservative).
        bracket_cost = (
            strike.yes_ask + strike.no_ask
            + 2.0 * cfg.kalshi_fee_cap_per_contract
        )
        ev.bracket_cost = bracket_cost
        if bracket_cost > cfg.max_bracket_cost:
            ev.reason = "BRACKET_COST_TOO_HIGH"
            return ev

        # --- 7. Cooldown ---
        if side in state.fired_sides:
            ev.reason = "ALREADY_FIRED_THIS_WINDOW"
            return ev

        # --- 6. Persistence ---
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
