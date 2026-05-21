"""Multi-strike portfolio executor (paper mode).

Manages N concurrent positions across distinct strikes for the
distributional-portfolio strategy. No Phase 2, no rescue — each
position is a single one-sided bet held to window close.

Per-tick:
  - Replays new positions from a PortfolioSignal if the strike isn't
    already held.
  - Records realised PnL at settlement.

Audit:
  - logs/<lane>_portfolio.jsonl
  - One record per entry, one per settlement.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging
    logger = logging.getLogger(__name__)

from src.sp500_bracket.config import SPBracketConfig
from src.sp500_bracket.portfolio_signal import PortfolioSignal, StrikeEdge


class PortfolioPhase(str, Enum):
    OPEN = "open"
    SETTLED = "settled"


@dataclass
class PortfolioPosition:
    position_id: str
    strike_ticker: str
    floor_strike: float
    side: str                       # "BUY_YES" / "BUY_NO"
    contracts: int
    fill_price: float
    entry_ts: float
    spx_at_entry: float
    edge_at_entry: float
    p_model_at_entry: float
    window_close_epoch: int
    event_ticker: str = ""
    phase: PortfolioPhase = PortfolioPhase.OPEN
    settled_spx: float = 0.0
    settled_yes_payoff: float = 0.0   # 1.0 if S_T ≥ K else 0.0
    pnl: float = 0.0                  # net of fees, total dollars


class PortfolioExecutor:
    def __init__(self, cfg: SPBracketConfig):
        self.cfg = cfg
        self._positions: list[PortfolioPosition] = []
        Path(cfg.portfolio_log).parent.mkdir(parents=True, exist_ok=True)

    # ---- introspection ----

    def positions(self) -> list[PortfolioPosition]:
        return list(self._positions)

    def open_count(self) -> int:
        return sum(1 for p in self._positions if p.phase == PortfolioPhase.OPEN)

    def open_strikes(self) -> set[str]:
        return {p.strike_ticker for p in self._positions if p.phase == PortfolioPhase.OPEN}

    # ---- entry ----

    def on_signal(self, sig: PortfolioSignal, *, event_ticker: str = "") -> list[PortfolioPosition]:
        """Open new positions for every chosen strike we don't already hold."""
        if not sig.chosen:
            return []
        open_set = self.open_strikes()
        opened: list[PortfolioPosition] = []
        for c in sig.chosen:
            if c.strike.ticker in open_set:
                continue
            pos = PortfolioPosition(
                position_id=uuid.uuid4().hex[:12],
                strike_ticker=c.strike.ticker,
                floor_strike=c.strike.floor_strike,
                side=c.side,
                contracts=c.contracts,
                fill_price=c.p_paid,
                entry_ts=sig.ts,
                spx_at_entry=sig.spx,
                edge_at_entry=c.edge,
                p_model_at_entry=c.p_model,
                window_close_epoch=sig.window_close_epoch,
                event_ticker=event_ticker,
            )
            self._positions.append(pos)
            opened.append(pos)
            self._log({
                "event_type": "portfolio_entry",
                "position_id": pos.position_id,
                "strike": pos.strike_ticker,
                "floor_strike": pos.floor_strike,
                "side": pos.side,
                "contracts": pos.contracts,
                "fill_price": pos.fill_price,
                "edge": pos.edge_at_entry,
                "p_model": pos.p_model_at_entry,
                "spx": pos.spx_at_entry,
                "event": pos.event_ticker,
                "gross_dollars": round(pos.contracts * pos.fill_price, 4),
            })
        return opened

    # ---- settlement ----

    def on_window_close(self, spx_close: float, *, now_epoch: float | None = None,
                        event_ticker: str = "") -> list[PortfolioPosition]:
        """Settle every open position scoped to a given event_ticker (or all if blank)."""
        now_epoch = now_epoch if now_epoch is not None else time.time()
        settled: list[PortfolioPosition] = []
        fee = self.cfg.kalshi_fee_cap_per_contract
        for pos in self._positions:
            if pos.phase != PortfolioPhase.OPEN:
                continue
            if event_ticker and pos.event_ticker and pos.event_ticker != event_ticker:
                continue
            pos.settled_spx = spx_close
            yes_payoff = 1.0 if spx_close >= pos.floor_strike else 0.0
            pos.settled_yes_payoff = yes_payoff
            no_payoff = 1.0 - yes_payoff
            if pos.side == "BUY_YES":
                payoff_per = yes_payoff
            else:
                payoff_per = no_payoff
            net_per = payoff_per - pos.fill_price - fee
            pos.pnl = round(net_per * pos.contracts, 4)
            pos.phase = PortfolioPhase.SETTLED
            settled.append(pos)
            self._log({
                "event_type": "portfolio_settle",
                "position_id": pos.position_id,
                "strike": pos.strike_ticker,
                "side": pos.side,
                "fill_price": pos.fill_price,
                "spx_close": spx_close,
                "yes_payoff": yes_payoff,
                "contracts": pos.contracts,
                "edge_at_entry": pos.edge_at_entry,
                "pnl": pos.pnl,
                "event": pos.event_ticker,
            })
        return settled

    # ---- audit ----

    def _log(self, payload: dict) -> None:
        record = {"ts": time.time(), "lane": self.cfg.lane, **payload}
        with open(self.cfg.portfolio_log, "a") as f:
            f.write(json.dumps(record) + "\n")
        logger.info(f"[portfolio:{self.cfg.lane}] {payload.get('event_type')} {payload}")
