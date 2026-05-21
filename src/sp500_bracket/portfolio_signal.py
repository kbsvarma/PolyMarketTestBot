"""Distributional portfolio signal.

Treats the 60-strike Kalshi ladder as the market's implied CDF over the
terminal SPX print. Compares it to our model CDF (GBM + realised vol +
seasonality + drift) and emits a per-strike trade vector to capture the
divergence.

Mathematical formulation
------------------------
For each strike i with floor K_i and quotes (yes_bid_i, yes_ask_i):
  yes_mid_i  = (yes_bid_i + yes_ask_i) / 2  ≈ market's P(S_T ≥ K_i)
  yes_ask_i  = price we pay to buy YES
  no_ask_i   = price we pay to buy NO
  P^model_i  = GBM probability that S_T ≥ K_i given current spot + vol

Per-strike trade candidates:
  BUY_YES edge_i = P^model_i - yes_ask_i - fee
  BUY_NO  edge_i = (1 - P^model_i) - no_ask_i - fee

For each strike pick the side with larger positive edge (or skip).

Fractional Kelly sizing on a binary bet (probability p, paid q, payoff $1):
  f* = (p - q) / (1 - q)      # full Kelly fraction
  f  = kelly_fraction × f*     # haircut for parameter uncertainty
  dollars_to_bet = bankroll × f
  contracts      = floor(dollars / q)

Portfolio constraints:
  - min_edge: skip strikes with |edge| < threshold
  - max_contracts_per_strike: cap concentration
  - max_total_gross_notional: cap dollar exposure across all positions
  - max_strikes_per_window: cap number of distinct positions

No correlation matrix yet — adjacent-strike payoffs are correlated but
the gross-notional cap + per-strike cap together give a usable haircut
on portfolio concentration without the matrix-algebra overhead.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Literal

from src.lag_signal import _estimate_fair_p_up
from src.sp500_bracket.config import SPBracketConfig
from src.sp500_bracket.seasonality import (
    hourly_vol_multiplier,
    vol_remaining_until_window_close,
)
from src.sp500_bracket.types import Strike


Side = Literal["BUY_YES", "BUY_NO"]


@dataclass
class StrikeEdge:
    """One strike's trade candidate."""
    strike: Strike
    side: Side
    p_model: float          # model's P(S_T ≥ K)
    p_paid: float           # market ask we'd pay for the chosen side
    edge: float             # p_model_side - p_paid - fee
    full_kelly_fraction: float
    sized_kelly_fraction: float
    contracts: int
    dollars_at_risk: float


@dataclass
class PortfolioSignal:
    ts: float
    spx: float
    window_close_epoch: int
    per_second_vol: float
    seasonality_mult: float
    candidates: list[StrikeEdge] = field(default_factory=list)
    chosen: list[StrikeEdge] = field(default_factory=list)
    skipped_low_edge: int = 0
    skipped_quote_missing: int = 0
    gross_notional_dollars: float = 0.0
    gross_notional_capped: bool = False
    rejection_reason: str = ""


class PortfolioSignalEvaluator:
    """Stateless per-tick evaluator. The runner constructs one of these and
    calls evaluate(ladder, spx_now, ...) every poll cycle."""

    def __init__(self, cfg: SPBracketConfig):
        self.cfg = cfg
        # Fallback per-second vol if the runner doesn't push a live update.
        seconds_per_year = 252.0 * 6.5 * 3600.0
        self._per_sec_vol = cfg.spx_annual_vol_pct / math.sqrt(seconds_per_year)

    def update_per_second_vol(self, per_second_vol: float) -> None:
        if per_second_vol > 0:
            self._per_sec_vol = per_second_vol

    # ------------------------------------------------------------------ #

    def evaluate(
        self,
        *,
        ladder: list[Strike],
        spx_now: float,
        window_close_epoch: int,
        now_epoch: float | None = None,
        bankroll_usd: float | None = None,
    ) -> PortfolioSignal:
        cfg = self.cfg
        now_epoch = now_epoch if now_epoch is not None else time.time()
        bankroll = bankroll_usd if bankroll_usd is not None else cfg.portfolio_bankroll_usd

        sig = PortfolioSignal(
            ts=now_epoch,
            spx=spx_now,
            window_close_epoch=window_close_epoch,
            per_second_vol=self._per_sec_vol,
            seasonality_mult=1.0,
        )

        if window_close_epoch <= now_epoch + cfg.portfolio_min_seconds_remaining:
            sig.rejection_reason = "TIME_GATE_FAIL"
            return sig
        if not ladder or spx_now <= 0:
            sig.rejection_reason = "NO_LADDER"
            return sig

        # Time-decayed effective vol (seasonality-weighted).
        if cfg.seasonality_enabled:
            sig.seasonality_mult = hourly_vol_multiplier(now_epoch)
            sigma_sqrtT = vol_remaining_until_window_close(
                per_second_vol=self._per_sec_vol,
                now_epoch=now_epoch,
                window_close_epoch=window_close_epoch,
            )
            time_rem = max(window_close_epoch - now_epoch, 1.0)
            effective_per_sec = sigma_sqrtT / math.sqrt(time_rem)
        else:
            effective_per_sec = self._per_sec_vol
            time_rem = max(window_close_epoch - now_epoch, 1.0)

        fee = cfg.kalshi_fee_cap_per_contract
        candidates: list[StrikeEdge] = []

        for strike in ladder:
            if strike.floor_strike <= 0:
                continue
            p_model = _estimate_fair_p_up(
                chainlink_price=spx_now,
                start_price=strike.floor_strike,
                time_remaining_seconds=time_rem,
                realized_vol_per_second=effective_per_sec,
            )
            # Build trade candidates from both sides.
            best: StrikeEdge | None = None
            for side, paid, p_side in (
                ("BUY_YES", strike.yes_ask, p_model),
                ("BUY_NO", strike.no_ask, 1.0 - p_model),
            ):
                if paid <= 0:
                    continue  # unquoted side
                edge = p_side - paid - fee
                if edge < cfg.portfolio_min_edge:
                    continue
                # Skip degenerate near-1 prices (no room for upside).
                if paid >= 0.97:
                    continue
                f_full = edge / max(1e-6, 1.0 - paid)
                f_sized = max(0.0, min(1.0, f_full * cfg.portfolio_kelly_fraction))
                dollars = bankroll * f_sized
                contracts = int(dollars / max(paid, 1e-6))
                if contracts < 1:
                    continue
                contracts = min(contracts, cfg.portfolio_max_contracts_per_strike)
                cand = StrikeEdge(
                    strike=strike,
                    side=side,                  # type: ignore[arg-type]
                    p_model=p_model,
                    p_paid=paid,
                    edge=edge,
                    full_kelly_fraction=f_full,
                    sized_kelly_fraction=f_sized,
                    contracts=contracts,
                    dollars_at_risk=contracts * paid,
                )
                if best is None or cand.edge > best.edge:
                    best = cand
            if best is not None:
                candidates.append(best)
            else:
                # Track why we skipped.
                if strike.yes_ask <= 0 and strike.no_ask <= 0:
                    sig.skipped_quote_missing += 1
                else:
                    sig.skipped_low_edge += 1

        sig.candidates = candidates

        # Rank by edge × contracts (dollar expected profit) and apply caps.
        ranked = sorted(candidates, key=lambda c: -c.edge * c.contracts)
        chosen: list[StrikeEdge] = []
        gross = 0.0
        capped = False
        for c in ranked[:cfg.portfolio_max_strikes_per_window]:
            if gross + c.dollars_at_risk > cfg.portfolio_max_gross_notional:
                # Shrink to remaining capacity.
                remaining = cfg.portfolio_max_gross_notional - gross
                if remaining < c.p_paid:
                    capped = True
                    break
                new_contracts = int(remaining / c.p_paid)
                if new_contracts < 1:
                    capped = True
                    break
                c.contracts = new_contracts
                c.dollars_at_risk = new_contracts * c.p_paid
                capped = True
            chosen.append(c)
            gross += c.dollars_at_risk

        sig.chosen = chosen
        sig.gross_notional_dollars = round(gross, 4)
        sig.gross_notional_capped = capped
        if not chosen:
            sig.rejection_reason = sig.rejection_reason or "NO_QUALIFYING_EDGES"
        return sig
