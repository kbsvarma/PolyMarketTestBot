"""Paper-mode bracket executor with smart exits + Kelly sizing.

Lifecycle:
  PHASE1_PENDING  — signal fired, simulating Phase 1 fill at next strike refresh
  PHASE1_FILLED   — Phase 1 leg open, watching opposite for reversal
  PHASE2_ARMED    — opposite ask reached the dynamic arm threshold
  BRACKET_LOCKED  — both legs filled, waiting for window close
  EXITED          — hard-stopped Phase 1 (sold opposite YES/NO at the ask)
  SETTLED         — window resolved, P&L recorded
  FAILED          — could not enter (no fill)

Exit gates added (vs. v1):
  - Hard adverse-move stop: SPX moved against entry by >= configured pct
  - Time stop: window has <= configured minutes left, opposite never armed
  - Dynamic Phase 2 arm threshold based on Phase 1 fill cost
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Literal

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging
    logger = logging.getLogger(__name__)

from src.sp500_bracket.config import SPBracketConfig
from src.sp500_bracket.signal import SignalEvent
from src.sp500_bracket.sizing import select_size
from src.sp500_bracket.types import Strike


Side = Literal["BUY_YES", "BUY_NO"]


class Phase(str, Enum):
    PHASE1_PENDING = "phase1_pending"
    PHASE1_FILLED = "phase1_filled"
    PHASE2_ARMED = "phase2_armed"
    BRACKET_LOCKED = "bracket_locked"
    EXITED = "exited"
    SETTLED = "settled"
    FAILED = "failed"


@dataclass
class BracketPosition:
    bracket_id: str
    event_ticker: str
    strike_ticker: str
    floor_strike: float
    momentum_side: Side
    opposite_side: Side

    contracts: int
    p1_fill_price: float = 0.0
    p1_fill_ts: float = 0.0
    p2_fill_price: float = 0.0
    p2_fill_ts: float = 0.0

    # Exit-path fields (when hard stop fires)
    exit_price: float = 0.0
    exit_ts: float = 0.0
    exit_reason: str = ""

    # Phase 2 arming
    opposite_floor_seen: float = 1.0
    opposite_arm_threshold: float = 0.45
    opposite_reclaim_delta: float = 0.01

    # Risk-tracking
    spx_at_signal: float = 0.0
    adverse_move_pct_threshold: float = 0.003
    window_open_epoch: int = 0
    window_close_epoch: int = 0
    last_observed_spx: float = 0.0
    last_observed_ts: float = 0.0

    phase: Phase = Phase.PHASE1_PENDING
    settled_spx: float = 0.0
    settled_yes_payoff: float = 0.0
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
        return sum(1 for p in self._positions if p.phase not in (Phase.SETTLED, Phase.FAILED, Phase.EXITED))

    def has_open_bracket_for_strike(self, strike_ticker: str) -> bool:
        return any(
            p.strike_ticker == strike_ticker
            and p.phase not in (Phase.SETTLED, Phase.FAILED, Phase.EXITED)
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
        opposite_ask = signal.no_ask if signal.side == "BUY_YES" else signal.yes_ask

        # Dynamic Phase 2 arm threshold: aim for a target combined cost (e.g. 0.92).
        # If Phase 1 cost was 0.55, we want Phase 2 ≤ 0.37 → arm at 0.37 + small buffer.
        if self.cfg.phase2_dynamic_arm_enabled:
            target_total = min(0.95, self.cfg.max_bracket_cost - 0.04)
            dynamic_arm = max(0.10, target_total - momentum_ask)
            arm_threshold = min(self.cfg.phase2_arm_threshold_static, dynamic_arm)
        else:
            arm_threshold = self.cfg.phase2_arm_threshold_static

        # Position size — Kelly if enabled, else static.
        bracket_cost_estimate = momentum_ask + opposite_ask + 2 * self.cfg.kalshi_fee_cap_per_contract
        win_payoff = max(0.01, 1.0 - bracket_cost_estimate)
        edge = max(0.0, signal.lag_gap)
        size = select_size(self.cfg, edge=edge, win_payoff=win_payoff)

        pos = BracketPosition(
            bracket_id=uuid.uuid4().hex[:12],
            event_ticker=signal.strike.ticker.split("-T")[0],
            strike_ticker=signal.strike.ticker,
            floor_strike=signal.strike.floor_strike,
            momentum_side=signal.side,
            opposite_side=opposite,
            contracts=size,
            opposite_arm_threshold=arm_threshold,
            spx_at_signal=signal.spx,
            adverse_move_pct_threshold=self.cfg.hard_exit_adverse_move_pct,
            window_close_epoch=int(signal.fired_at_epoch + signal.minutes_remaining * 60),
        )
        pos.p1_fill_price = momentum_ask
        pos.p1_fill_ts = signal.fired_at_epoch
        pos.last_observed_spx = signal.spx
        pos.last_observed_ts = signal.fired_at_epoch
        pos.phase = Phase.PHASE1_FILLED
        self._positions.append(pos)
        self._log_event("phase1_filled", {
            "bracket_id": pos.bracket_id,
            "strike": pos.strike_ticker,
            "momentum_side": pos.momentum_side,
            "fill_price": pos.p1_fill_price,
            "contracts": pos.contracts,
            "spx_at_signal": pos.spx_at_signal,
            "edge": edge,
            "estimated_bracket_cost": bracket_cost_estimate,
            "phase2_arm_threshold": pos.opposite_arm_threshold,
            "kelly_sizing": self.cfg.kelly_sizing_enabled,
        })
        return pos

    def on_market_update(
        self,
        strike: Strike,
        now_epoch: float | None = None,
        *,
        spx_now: float | None = None,
    ) -> None:
        now_epoch = now_epoch if now_epoch is not None else time.time()
        for pos in self._positions:
            if pos.strike_ticker != strike.ticker:
                continue
            if spx_now is not None:
                pos.last_observed_spx = spx_now
                pos.last_observed_ts = now_epoch

            # Exit gates run before Phase 2 logic so a hard stop wins.
            if pos.phase in (Phase.PHASE1_FILLED, Phase.PHASE2_ARMED):
                exited = self._check_hard_exit(pos, strike, now_epoch)
                if exited:
                    continue
                exited = self._check_time_stop(pos, strike, now_epoch)
                if exited:
                    continue

            if pos.phase == Phase.PHASE1_FILLED:
                self._maybe_arm_phase2(pos, strike, now_epoch)
            elif pos.phase == Phase.PHASE2_ARMED:
                self._maybe_lock_phase2(pos, strike, now_epoch)

    def on_window_close(self, spx_close: float, now_epoch: float | None = None) -> list[BracketPosition]:
        now_epoch = now_epoch if now_epoch is not None else time.time()
        settled: list[BracketPosition] = []
        for pos in self._positions:
            if pos.phase in (Phase.SETTLED, Phase.FAILED):
                continue
            self._settle(pos, spx_close, now_epoch)
            settled.append(pos)
        return settled

    # ---- exit gates ----

    def _check_hard_exit(self, pos: BracketPosition, strike: Strike, now_epoch: float) -> bool:
        if not self.cfg.hard_exit_enabled or pos.spx_at_signal <= 0 or pos.last_observed_spx <= 0:
            return False
        # Direction we expect SPX to move post-signal:
        #   BUY_YES → want SPX up
        #   BUY_NO  → want SPX down
        wanted = 1 if pos.momentum_side == "BUY_YES" else -1
        move = (pos.last_observed_spx - pos.spx_at_signal) / pos.spx_at_signal
        # Adverse move = movement *against* the wanted direction.
        adverse = -wanted * move
        if adverse < pos.adverse_move_pct_threshold:
            return False
        # Trigger exit by selling momentum leg at the bid (or opposite ask if we're hedged).
        momentum_bid = strike.yes_bid if pos.momentum_side == "BUY_YES" else strike.no_bid
        if momentum_bid <= 0:
            momentum_bid = max(0.01, pos.p1_fill_price - 0.10)  # fallback assumption
        pos.exit_price = momentum_bid
        pos.exit_ts = now_epoch
        pos.exit_reason = f"HARD_EXIT_ADVERSE_{adverse*100:.2f}pct"
        pos.phase = Phase.EXITED
        self._log_event("hard_exit", {
            "bracket_id": pos.bracket_id,
            "strike": pos.strike_ticker,
            "momentum_side": pos.momentum_side,
            "p1_fill_price": pos.p1_fill_price,
            "exit_price": pos.exit_price,
            "adverse_move_pct": round(adverse, 5),
        })
        return True

    def _check_time_stop(self, pos: BracketPosition, strike: Strike, now_epoch: float) -> bool:
        if not self.cfg.time_stop_enabled or pos.window_close_epoch <= 0:
            return False
        mins_left = (pos.window_close_epoch - now_epoch) / 60.0
        if mins_left > self.cfg.time_stop_minutes_before_close:
            return False
        # Only fire time stop if NOT bracket-locked (Phase 1 alone is exposed).
        if pos.phase not in (Phase.PHASE1_FILLED, Phase.PHASE2_ARMED):
            return False
        momentum_bid = strike.yes_bid if pos.momentum_side == "BUY_YES" else strike.no_bid
        if momentum_bid <= 0:
            momentum_bid = max(0.01, pos.p1_fill_price - 0.10)
        pos.exit_price = momentum_bid
        pos.exit_ts = now_epoch
        pos.exit_reason = f"TIME_STOP_{mins_left:.1f}min"
        pos.phase = Phase.EXITED
        self._log_event("time_stop", {
            "bracket_id": pos.bracket_id,
            "minutes_left": mins_left,
            "exit_price": pos.exit_price,
            "p1_fill_price": pos.p1_fill_price,
        })
        return True

    # ---- Phase 2 ----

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
                "arm_threshold": pos.opposite_arm_threshold,
            })

    def _maybe_lock_phase2(self, pos: BracketPosition, strike: Strike, now_epoch: float) -> None:
        opp_ask = strike.no_ask if pos.opposite_side == "BUY_NO" else strike.yes_ask
        if opp_ask <= 0:
            return
        if opp_ask < pos.opposite_floor_seen:
            pos.opposite_floor_seen = opp_ask
            return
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
        yes_payoff = pos.settled_yes_payoff
        no_payoff = 1.0 - yes_payoff

        if pos.phase == Phase.EXITED:
            # Sold Phase 1 mid-window — realised PnL = exit - entry.
            p1_pnl_per = pos.exit_price - pos.p1_fill_price
            p2_pnl_per = 0.0
            legs_for_fees = 2  # entry + exit
            pos.notes.append(f"phase1_exited:{pos.exit_reason}")
        else:
            # Hold to settlement.
            if pos.momentum_side == "BUY_YES":
                p1_pnl_per = yes_payoff - pos.p1_fill_price
            else:
                p1_pnl_per = no_payoff - pos.p1_fill_price

            if pos.phase == Phase.BRACKET_LOCKED:
                if pos.opposite_side == "BUY_YES":
                    p2_pnl_per = yes_payoff - pos.p2_fill_price
                else:
                    p2_pnl_per = no_payoff - pos.p2_fill_price
                legs_for_fees = 2
            else:
                p2_pnl_per = 0.0
                legs_for_fees = 1
                pos.notes.append("phase2_never_locked")

        fee_per_leg = self.cfg.kalshi_fee_cap_per_contract
        fees_per_contract = legs_for_fees * fee_per_leg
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
            "exit_price": pos.exit_price,
            "exit_reason": pos.exit_reason,
            "p1_pnl_per": round(p1_pnl_per, 4),
            "p2_pnl_per": round(p2_pnl_per, 4),
            "fees_per_contract": fees_per_contract,
            "net_pnl_per_contract": round(net_pnl_per, 4),
            "contracts": pos.contracts,
            "total_pnl": round(pos.pnl, 4),
            "notes": pos.notes,
        })

    # ---- audit ----

    def _log_event(self, event_type: str, payload: dict) -> None:
        record = {"ts": time.time(), "lane": self.cfg.lane, "event_type": event_type, **payload}
        with open(self.cfg.bracket_log, "a") as f:
            f.write(json.dumps(record) + "\n")
        logger.info(f"[bracket:{self.cfg.lane}] {event_type} {payload}")
