"""Kalshi KXINXU event/strike discovery + orderbook fetching (httpx-based)."""
from __future__ import annotations

import re
import time
from typing import Any

import httpx

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging
    logger = logging.getLogger(__name__)

from src.sp500_bracket.types import HourlyEvent, Strike, pick_atm_strike  # re-exports

__all__ = ["HourlyEvent", "Strike", "pick_atm_strike", "KalshiMarketClient"]


_HEADERS = {"User-Agent": "SPBracketBot/1.0"}
_STRIKE_RE = re.compile(r"-T(\d+(?:\.\d+)?)$")


class KalshiMarketClient:
    """Read-only Kalshi public-API client. No auth needed for market data."""

    def __init__(self, base_url: str, series_ticker: str):
        self.base_url = base_url.rstrip("/")
        self.series_ticker = series_ticker
        self._http = httpx.AsyncClient(timeout=15.0, headers=_HEADERS)

    async def close(self) -> None:
        await self._http.aclose()

    async def fetch_open_events(self) -> list[HourlyEvent]:
        url = f"{self.base_url}/events"
        r = await self._http.get(url, params={
            "series_ticker": self.series_ticker,
            "status": "open",
            "limit": 50,
        })
        r.raise_for_status()
        data = r.json()
        out: list[HourlyEvent] = []
        for e in data.get("events", []):
            close_iso = e.get("close_time") or e.get("strike_date") or e.get("expected_expiration_time")
            close_epoch = _parse_iso8601_to_epoch(close_iso) if close_iso else 0
            out.append(HourlyEvent(
                event_ticker=e.get("event_ticker", ""),
                title=e.get("title", ""),
                close_time_epoch=close_epoch,
            ))
        out.sort(key=lambda ev: ev.close_time_epoch)
        return out

    async def fetch_strikes(self, event_ticker: str) -> list[Strike]:
        url = f"{self.base_url}/markets"
        r = await self._http.get(url, params={"event_ticker": event_ticker, "limit": 200})
        r.raise_for_status()
        data = r.json()
        strikes: list[Strike] = []
        for m in data.get("markets", []):
            ticker = m.get("ticker", "")
            floor = m.get("floor_strike")
            if floor is None:
                match = _STRIKE_RE.search(ticker)
                if not match:
                    continue
                floor = float(match.group(1)) + 0.0001
            strikes.append(Strike(
                ticker=ticker,
                floor_strike=float(floor),
                yes_bid=_cents(m.get("yes_bid")),
                yes_ask=_cents(m.get("yes_ask")),
                no_bid=_cents(m.get("no_bid")),
                no_ask=_cents(m.get("no_ask")),
                yes_bid_size=int(m.get("yes_bid_size") or 0),
                yes_ask_size=int(m.get("yes_ask_size") or 0),
                no_bid_size=int(m.get("no_bid_size") or 0),
                no_ask_size=int(m.get("no_ask_size") or 0),
                last_fetched=time.time(),
            ))
        strikes.sort(key=lambda s: s.floor_strike)
        return strikes

    async def fetch_orderbook(self, ticker: str) -> dict[str, Any]:
        url = f"{self.base_url}/markets/{ticker}/orderbook"
        r = await self._http.get(url)
        r.raise_for_status()
        return r.json()


def _cents(v: Any) -> float:
    """Kalshi quotes prices in integer cents (0..100). Convert to dollars."""
    if v is None or v == "":
        return 0.0
    try:
        return float(v) / 100.0
    except (TypeError, ValueError):
        return 0.0


def _parse_iso8601_to_epoch(s: str) -> int:
    from datetime import datetime, timezone
    try:
        s2 = s.replace("Z", "+00:00")
        dt = datetime.fromisoformat(s2)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except Exception:
        return 0
