"""Position sizing — fractional Kelly for the bracket strategy.

Given an estimated edge (lag_gap) and known max-loss bound (bracket cost or
unhedged premium), Kelly fraction = edge / variance ≈ edge / (1-cost)^2 for
near-binary payoffs. We use a fractional Kelly (default 1/4) to control
drawdowns and account for parameter uncertainty in the edge estimate.

Output is bounded between min and max contract counts so a single bad
estimate can't size up catastrophically.
"""
from __future__ import annotations

from src.sp500_bracket.config import SPBracketConfig


def kelly_contracts(
    *,
    cfg: SPBracketConfig,
    edge: float,
    win_payoff: float,          # net win per contract (~ 1 - bracket_cost)
    bankroll_usd: float | None = None,
    contract_notional: float = 1.0,
) -> int:
    """Return contract count.

    For a near-binary payoff at probability `p` (fair) vs price `q` (paid):
      Kelly fraction f* ≈ (p - q) / (win_payoff * (1 - q))
    We use the simplified `edge / win_payoff` as a stable approximation
    and apply `cfg.kelly_fraction` as a haircut.
    """
    if win_payoff <= 0 or edge <= 0:
        return cfg.kelly_min_contracts

    bankroll = bankroll_usd if bankroll_usd is not None else cfg.kelly_bankroll_usd
    if bankroll <= 0:
        return cfg.kelly_min_contracts

    f_full = edge / max(win_payoff, 1e-6)
    f = max(0.0, min(1.0, f_full * cfg.kelly_fraction))
    dollar_size = bankroll * f
    contracts = int(dollar_size / max(contract_notional, 1e-6))

    if contracts < cfg.kelly_min_contracts:
        return cfg.kelly_min_contracts
    if contracts > cfg.kelly_max_contracts:
        return cfg.kelly_max_contracts
    return contracts


def static_contracts(cfg: SPBracketConfig) -> int:
    return cfg.contracts_per_bracket


def select_size(cfg: SPBracketConfig, *, edge: float, win_payoff: float) -> int:
    if cfg.kelly_sizing_enabled:
        return kelly_contracts(cfg=cfg, edge=edge, win_payoff=win_payoff)
    return static_contracts(cfg)
