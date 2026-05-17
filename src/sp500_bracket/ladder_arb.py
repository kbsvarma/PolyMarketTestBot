"""Ladder arbitrage detector for Kalshi 'greater_or_equal' digital strips.

For a strip of strikes K_1 < K_2 < ... < K_n with prices P_i = P(close ≥ K_i):

  Monotonicity:  P_i  ≥  P_{i+1}     for all i  (higher bar = less likely)
  Convexity:     P_{i-1} - 2·P_i + P_{i+1}  ≥  0   (butterfly is non-negative)

Both must hold under no-arbitrage.

When market prices violate these, free money exists:
  - Monotonicity violation P_i < P_{i+1}: buy NO on K_{i+1} + buy YES on K_i,
    total cost (1 - P_{i+1}) + P_i  =  1 + (P_i - P_{i+1})  <  1.  Pays exactly $1
    regardless of where SPX settles (since K_i < K_{i+1}: either both YES pay,
    both NO pay, or NO_{i+1} pays + YES_i pays).
  - Butterfly violation: a tradable spread combo locks negative cost for a payout.

The detector inspects 'yes_ask' (price you pay to take the long side) and
'no_ask' (price you pay to take the short side). Fees and minimum spread
buffer are applied conservatively so the reported edge is net.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging
    logger = logging.getLogger(__name__)

from src.sp500_bracket.config import SPBracketConfig
from src.sp500_bracket.types import Strike

ArbKind = Literal["MONOTONICITY", "BUTTERFLY"]


@dataclass
class ArbOpportunity:
    kind: ArbKind
    leg_tickers: list[str]
    leg_sides: list[str]            # "BUY_YES" / "BUY_NO"
    leg_prices: list[float]
    leg_floors: list[float]
    gross_edge_per_contract: float  # before fees
    net_edge_per_contract: float    # after fees
    max_contracts: int              # min ask-side depth across legs
    description: str


class LadderArbDetector:
    def __init__(self, cfg: SPBracketConfig):
        self.cfg = cfg
        # Fee buffer per leg (one fee per leg of the trade).
        self._fee_per_leg = cfg.kalshi_fee_cap_per_contract
        # Don't flag tiny edges that lose to slippage.
        self._min_net_edge = 0.005  # 0.5¢ per contract minimum
        Path(cfg.ladder_arb_log).parent.mkdir(parents=True, exist_ok=True)

    def scan(self, strikes: list[Strike]) -> list[ArbOpportunity]:
        """Return all monotonicity + butterfly violations with net edge > floor."""
        if len(strikes) < 2:
            return []
        # Strikes are expected sorted by floor; defensively sort.
        sk = sorted(strikes, key=lambda s: s.floor_strike)
        out: list[ArbOpportunity] = []

        for i in range(len(sk) - 1):
            a = sk[i]      # lower strike — YES is "more likely"
            b = sk[i + 1]  # higher strike — YES is "less likely"
            # We can only trade where both sides are quoted with non-zero ask.
            if a.yes_ask <= 0 or b.no_ask <= 0:
                continue
            # Monotonicity arb: buy YES on a + buy NO on b.
            # Cost = a.yes_ask + b.no_ask. Pays $1 if a.floor ≤ SPX < b.floor OR
            # SPX < a.floor OR SPX ≥ b.floor (i.e., always — but only one leg pays
            # per scenario; the combo is structurally riskless ONLY when:
            #   pricing is consistent with no-arb → cost ≥ 1
            # Cost < 1 - fees → arbitrage.
            cost = a.yes_ask + b.no_ask
            gross_edge = 1.0 - cost
            net_edge = gross_edge - 2 * self._fee_per_leg
            if net_edge >= self._min_net_edge:
                max_contracts = min(a.yes_ask_size or 0, b.no_ask_size or 0)
                if max_contracts <= 0:
                    # Depth unknown — record but flag.
                    max_contracts = 1
                out.append(ArbOpportunity(
                    kind="MONOTONICITY",
                    leg_tickers=[a.ticker, b.ticker],
                    leg_sides=["BUY_YES", "BUY_NO"],
                    leg_prices=[a.yes_ask, b.no_ask],
                    leg_floors=[a.floor_strike, b.floor_strike],
                    gross_edge_per_contract=gross_edge,
                    net_edge_per_contract=net_edge,
                    max_contracts=max_contracts,
                    description=(
                        f"Monotonicity violation: P({a.floor_strike})={a.yes_ask:.3f} + "
                        f"P(<{b.floor_strike})={b.no_ask:.3f} = {cost:.3f} < $1"
                    ),
                ))

        # Butterfly check: for triplets (K_{i-1}, K_i, K_{i+1}) with equal spacing,
        # butterfly = P(K_{i-1}) - 2·P(K_i) + P(K_{i+1}) ≥ 0.
        # Tradable via: buy YES on K_{i-1}, sell 2× YES on K_i, buy YES on K_{i+1}.
        # On Kalshi we can't short YES cheaply; instead a synthetic short-YES =
        # buy NO. Equivalent payout: long_a + 2*short_b + long_c → cost ≈ a.yes + 2*b.no + c.yes
        # which is bounded but checking the simpler bid/ask price relationship
        # tells us when there's a likely arb even without trading the butterfly.
        for i in range(1, len(sk) - 1):
            a, b, c = sk[i - 1], sk[i], sk[i + 1]
            # Require equal strike spacing.
            sp1 = b.floor_strike - a.floor_strike
            sp2 = c.floor_strike - b.floor_strike
            if abs(sp1 - sp2) > 0.01:
                continue
            if a.yes_ask <= 0 or b.no_ask <= 0 or c.yes_ask <= 0:
                continue
            # Synthetic butterfly cost (all buys):
            #   buy YES(a) + 2*buy NO(b) + buy YES(c)
            # Payout breakdown by close S:
            #   S < a: YES_a=0, NO_b=1 (x2), YES_c=0 → payoff 2
            #   a ≤ S < b: YES_a=1, NO_b=1 (x2), YES_c=0 → payoff 3
            #   b ≤ S < c: YES_a=1, NO_b=0, YES_c=0 → payoff 1
            #   S ≥ c: YES_a=1, NO_b=0, YES_c=1 → payoff 2
            # Min payoff = 1. So arb if cost < 1 - fees.
            cost = a.yes_ask + 2 * b.no_ask + c.yes_ask
            min_payoff = 1.0
            gross_edge = min_payoff - cost
            net_edge = gross_edge - 4 * self._fee_per_leg
            if net_edge >= self._min_net_edge:
                max_contracts = min(
                    a.yes_ask_size or 0,
                    (b.no_ask_size or 0) // 2,
                    c.yes_ask_size or 0,
                )
                if max_contracts <= 0:
                    max_contracts = 1
                out.append(ArbOpportunity(
                    kind="BUTTERFLY",
                    leg_tickers=[a.ticker, b.ticker, c.ticker],
                    leg_sides=["BUY_YES", "BUY_NO_x2", "BUY_YES"],
                    leg_prices=[a.yes_ask, b.no_ask, c.yes_ask],
                    leg_floors=[a.floor_strike, b.floor_strike, c.floor_strike],
                    gross_edge_per_contract=gross_edge,
                    net_edge_per_contract=net_edge,
                    max_contracts=max_contracts,
                    description=(
                        f"Butterfly violation at K={b.floor_strike}: "
                        f"cost {cost:.3f} < $1 min payoff"
                    ),
                ))
        return out

    def log(self, opp: ArbOpportunity, event_ticker: str, spx: float) -> None:
        rec = {
            "ts": time.time(),
            "lane": self.cfg.lane,
            "event_ticker": event_ticker,
            "spx": spx,
            "kind": opp.kind,
            "legs": list(zip(opp.leg_tickers, opp.leg_sides, opp.leg_prices)),
            "floors": opp.leg_floors,
            "gross_edge_per_contract": round(opp.gross_edge_per_contract, 4),
            "net_edge_per_contract": round(opp.net_edge_per_contract, 4),
            "max_contracts": opp.max_contracts,
            "description": opp.description,
        }
        with open(self.cfg.ladder_arb_log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"[ladder_arb:{self.cfg.lane}] {opp.kind} edge={opp.net_edge_per_contract:.3f}¢ depth={opp.max_contracts} — {opp.description}")
