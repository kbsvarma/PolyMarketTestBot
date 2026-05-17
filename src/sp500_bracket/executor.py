"""Paper-mode bracket executor for KXINXU hourly markets.

Lifecycle:
  PHASE1_PENDING  — signal fired, simulating Phase 1 fill at next strike refresh
  PHASE1_FILLED   — Phase 1 leg open, watching opposite for reversal
  PHASE2_ARMED    — opposite ask reached a floor; waiting for reversal lock
  BRACKET_LOCKED  — both legs filled, waiting for window close
  SETTLED         — window resolved, P&L recorded

No live orders are placed. Fills are simulated against the best ask seen at
poll time. P&L is computed deterministically once we know whether SPX closed
above the strike.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Literal

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging
    logger = logging.getLogger(__name__)

from src.sp500_bracket.config import SPBracketConfig
from src.sp500_bracket.types import Strike
from src.sp500_bracket.signal import SignalEvent


Side = Literal["BUY_YES", "BUY_NO"]


class Phase(str, Enum):
    PHASE1_PENDING = "phase1_pending"
    PHASE1_FILLED = "phase1_filled"
    PHASE2_ARMED = "phase2_armed"
    BRACKET_LOCKED = "bracket_locked"
    SETTLED = "settled"
    FAILED = "failed"


@dataclass
class BracketPosition:
    bracket_id: str
    event_ticker: str
    strike_ticker: str
    floor_strike: float
    momentum_side: Side                  # BUY_YES if SPX > strike at signal, else BUY_NO
    opposite_side: Side                  # the other leg

    contracts: int
    p1_fill_price: float = 0.0
    p1_fill_ts: float = 0.0
    p2_fill_price: float = 0.0
    p2_fill_ts: float = 0.0

    # Phase 2 arming state
    opposite_floor_seen: float = 1.0     # tracks how low opposite ask got
    opposite_arm_threshold: float = 0.45 # arm Phase 2 once opposite ask seen at/below this
    opposite_reclaim_delta: float = 0.01 # lock Phase 2 once opposite rises this much from floor

    window_open_epoch: int = 0
    window_close_epoch: int = 0
    spx_at_signal: float = 0.0

    phase: Phase = Phase.PHASE1_PENDING
    settled_spx: float = 0.0
    settled_yes_payoff: float = 0.0   # 1.0 if SPX_close >= floor, else 0.0
    pnl: float = 0.0
    notes: list[str] = field(default_factory=list)


class PaperBracketExecutor:
    def __init__(self, cfg: SPBracketConfig):
        self.cfg = cfg
        self._positions: list[BracketPosition] = []
        Path(cfg.bracket_log).parent.mkdir(parents=True, exist_ok=True)

    # ---- public API ----

    def positions(self) -> list[BracketPosition]:
        return list(self._positions)

    def open_count(self) -> int:
        return sum(1 for p in self._positions if p.phase not in (Phase.SETTLED, Phase.FAILED))

    def has_open_bracket_for_strike(self, strike_ticker: str) -> bool:
        return any(
            p.strike_ticker == strike_ticker and p.phase not in (Phase.SETTLED, Phase.FAILED)
            for p in self._positions
        )

    def on_signal(self, signal: SignalEvent) -> BracketPosition | None:
        if not signal.fired or signal.side is None or signal.strike is None:
            return None
        if self.open_count() >= self.cfg.max_concurrent_brackets:
            self._log_event("rejected_max_concurrent", {"strike": signal.strike.ticker})
            return None

        opposite: Side = "BUY_NO" if signal.side == "BUY_YES" else "BUY_YES"
        momentum_ask = signal.yes_ask if signal.side == "BUY_YES" else signal.no_ask

        pos = BracketPosition(
            bracket_id=uuid.uuid4().hex[:12],
            event_ticker=signal.strike.ticker.split("-T")[0],
            strike_ticker=signal.strike.ticker,
            floor_strike=signal.strike.floor_strike,
            momentum_side=signal.side,
            opposite_side=opposite,
            contracts=self.cfg.contracts_per_bracket,
            window_close_epoch=int(signal.fired_at_epoch + signal.minutes_remaining * 60),
            spx_at_signal=signal.spx,
        )
        # Simulate immediate Phase 1 fill at the seen ask (paper assumption).
        pos.p1_fill_price = momentum_ask
        pos.p1_fill_ts = signal.fired_at_epoch
        pos.phase = Phase.PHASE1_FILLED
        self._positions.append(pos)
        self._log_event("phase1_filled", {
            "bracket_id": pos.bracket_id,
            "strike": pos.strike_ticker,
            "momentum_side": pos.momentum_side,
            "fill_price": pos.p1_fill_price,
            "contracts": pos.contracts,
            "spx_at_signal": pos.spx_at_signal,
            "bracket_cost_signal": signal.bracket_cost,
        })
        return pos

    def on_market_update(self, strike: Strike, now_epoch: float | None = None) -> None:
        """Called every poll cycle with refreshed strike quotes.

        Drives Phase 2 arming, lock, and bracket monitoring.
        """
        now_epoch = now_epoch if now_epoch is not None else time.time()
        for pos in self._positions:
            if pos.strike_ticker != strike.ticker:
                continue
            if pos.phase == Phase.PHASE1_FILLED:
                self._maybe_arm_phase2(pos, strike, now_epoch)
            elif pos.phase == Phase.PHASE2_ARMED:
                self._maybe_lock_phase2(pos, strike, now_epoch)

    def on_window_close(self, spx_close: float, now_epoch: float | None = None) -> list[BracketPosition]:
        """Settle every open bracket at the given SPX close print. Returns settled list."""
        now_epoch = now_epoch if now_epoch is not None else time.time()
        settled: list[BracketPosition] = []
        for pos in self._positions:
            if pos.phase in (Phase.SETTLED, Phase.FAILED):
                continue
            self._settle(pos, spx_close, now_epoch)
            settled.append(pos)
        return settled

    # ---- Phase 2 helpers ----

    def _maybe_arm_phase2(self, pos: BracketPosition, strike: Strike, now_epoch: float) -> None:
        opp_ask = strike.no_ask if pos.opposite_side == "BUY_NO" else strike.yes_ask
        if opp_ask <= 0:
            return
        if opp_ask < pos.opposite_floor_seen:
            pos.opposite_floor_seen = opp_ask
        if opp_ask <= pos.opposite_arm_threshold:
            pos.phase = Phase.PHASE2_ARMED
            self._log_event("phase2_armed", {
                "bracket_id": pos.bracket_id,
                "opposite_floor_seen": pos.opposite_floor_seen,
                "opposite_ask": opp_ask,
            })

    def _maybe_lock_phase2(self, pos: BracketPosition, strike: Strike, now_epoch: float) -> None:
        opp_ask = strike.no_ask if pos.opposite_side == "BUY_NO" else strike.yes_ask
        if opp_ask <= 0:
            return
        if opp_ask < pos.opposite_floor_seen:
            pos.opposite_floor_seen = opp_ask
            return
        # Lock when opposite reclaims floor + delta.
        if opp_ask >= pos.opposite_floor_seen + pos.opposite_reclaim_delta:
            pos.p2_fill_price = opp_ask
            pos.p2_fill_ts = now_epoch
            pos.phase = Phase.BRACKET_LOCKED
            total_cost = pos.p1_fill_price + pos.p2_fill_price
            self._log_event("bracket_locked", {
                "bracket_id": pos.bracket_id,
                "p1_price": pos.p1_fill_price,
                "p2_price": pos.p2_fill_price,
                "total_cost": total_cost,
                "expected_pnl_per_contract": 1.0 - total_cost - 2 * self.cfg.kalshi_fee_cap_per_contract,
            })

    # ---- settlement ----

    def _settle(self, pos: BracketPosition, spx_close: float, now_epoch: float) -> None:
        pos.settled_spx = spx_close
        pos.settled_yes_payoff = 1.0 if spx_close >= pos.floor_strike else 0.0

        # Per-contract payoff for each leg.
        # YES pays $1 if close >= strike; NO pays $1 if close < strike.
        yes_payoff = pos.settled_yes_payoff
        no_payoff = 1.0 - yes_payoff

        # P1 cost + payoff
        if pos.momentum_side == "BUY_YES":
            p1_pnl_per = yes_payoff - pos.p1_fill_price
        else:
            p1_pnl_per = no_payoff - pos.p1_fill_price

        # P2 cost + payoff (zero if never locked)
        if pos.phase == Phase.BRACKET_LOCKED:
            if pos.opposite_side == "BUY_YES":
                p2_pnl_per = yes_payoff - pos.p2_fill_price
            else:
                p2_pnl_per = no_payoff - pos.p2_fill_price
        else:
            p2_pnl_per = 0.0
            pos.notes.append("phase2_never_locked")

        # Approximate fees: cap per contract per leg (Kalshi quadratic, conservative).
        fee_per_leg = self.cfg.kalshi_fee_cap_per_contract
        legs = 2 if pos.phase == Phase.BRACKET_LOCKED else 1
        fees_per_contract = legs * fee_per_leg

        net_pnl_per = p1_pnl_per + p2_pnl_per - fees_per_contract
        pos.pnl = net_pnl_per * pos.contracts
        pos.phase = Phase.SETTLED

        self._log_event("settled", {
            "bracket_id": pos.bracket_id,
            "strike": pos.strike_ticker,
            "floor_strike": pos.floor_strike,
            "spx_close": spx_close,
            "yes_payoff": yes_payoff,
            "p1_side": pos.momentum_side,
            "p1_price": pos.p1_fill_price,
            "p2_side": pos.opposite_side if pos.p2_fill_price > 0 else None,
            "p2_price": pos.p2_fill_price,
            "p1_pnl_per": round(p1_pnl_per, 4),
            "p2_pnl_per": round(p2_pnl_per, 4),
            "fees_per_contract": fees_per_contract,
            "net_pnl_per_contract": round(net_pnl_per, 4),
            "contracts": pos.contracts,
            "total_pnl": round(pos.pnl, 4),
            "notes": pos.notes,
        })

    # ---- audit log ----

    def _log_event(self, event_type: str, payload: dict) -> None:
        record = {
            "ts": time.time(),
            "event_type": event_type,
            **payload,
        }
        with open(self.cfg.bracket_log, "a") as f:
            f.write(json.dumps(record) + "\n")
        logger.info(f"[bracket] {event_type} {payload}")
