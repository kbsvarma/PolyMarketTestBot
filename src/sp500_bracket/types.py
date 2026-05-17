"""Pure-Python data models for the S&P bracket strategy.

Kept network-free so the signal/executor logic can be tested without httpx.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Bar:
    """A single 1-minute OHLC bar of the upstream cash/futures price."""
    epoch: int
    close: float


@dataclass
class Strike:
    ticker: str
    floor_strike: float           # contract pays if SPX >= floor_strike
    yes_bid: float = 0.0          # dollars (0..1)
    yes_ask: float = 0.0
    no_bid: float = 0.0
    no_ask: float = 0.0
    yes_bid_size: int = 0
    yes_ask_size: int = 0
    no_bid_size: int = 0
    no_ask_size: int = 0
    last_fetched: float = 0.0


@dataclass
class HourlyEvent:
    event_ticker: str
    title: str
    close_time_epoch: int
    strikes: list[Strike] = field(default_factory=list)
    spx_open: float | None = None


def pick_atm_strike(strikes: list[Strike], spx: float) -> Strike | None:
    """Choose strike whose floor is closest to current SPX. Prefer quoted strikes."""
    if not strikes:
        return None
    quoted = [s for s in strikes if (s.yes_ask > 0 and s.no_ask > 0)]
    pool = quoted or strikes
    return min(pool, key=lambda s: abs(s.floor_strike - spx))
