"""SPX (^GSPC) real-time price feed via Yahoo Finance chart endpoint.

Free, no auth required. Updates near-real-time during NYSE RTH.
After hours, the last regular-session price is returned.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

import httpx

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging
    logger = logging.getLogger(__name__)


_YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SPBracketBot/1.0)"}


@dataclass
class SPXTick:
    ts: float          # local epoch seconds when tick was fetched
    last: float        # latest SPX print
    market_state: str  # "REGULAR", "PRE", "POST", "CLOSED"
    market_time: int   # exchange timestamp of the price


class SPXFeed:
    """Polls Yahoo Finance for the latest SPX price. Caches between polls."""

    def __init__(self, symbol: str = "^GSPC", poll_interval: float = 5.0):
        self.symbol = symbol
        self.poll_interval = poll_interval
        self._client = httpx.AsyncClient(timeout=10.0, headers=_HEADERS)
        self._last_tick: SPXTick | None = None
        self._last_fetch_attempt: float = 0.0
        self._consecutive_failures: int = 0

    async def close(self) -> None:
        await self._client.aclose()

    async def fetch_once(self) -> SPXTick | None:
        """Fetch one snapshot. Returns None on failure (caller can keep using cache)."""
        url = _YAHOO_CHART_URL.format(symbol=self.symbol)
        try:
            self._last_fetch_attempt = time.time()
            r = await self._client.get(url, params={"interval": "1m", "range": "1d"})
            r.raise_for_status()
            payload = r.json()
            result = payload.get("chart", {}).get("result")
            if not result:
                self._consecutive_failures += 1
                return None
            meta = result[0].get("meta", {})
            last = meta.get("regularMarketPrice")
            if last is None or last <= 0:
                self._consecutive_failures += 1
                return None
            tick = SPXTick(
                ts=time.time(),
                last=float(last),
                market_state=str(meta.get("marketState") or "UNKNOWN"),
                market_time=int(meta.get("regularMarketTime") or 0),
            )
            self._last_tick = tick
            self._consecutive_failures = 0
            return tick
        except Exception as e:  # noqa: BLE001
            self._consecutive_failures += 1
            if self._consecutive_failures % 5 == 1:
                logger.warning(f"SPXFeed fetch failed (n={self._consecutive_failures}): {e!r}")
            return None

    def last_tick(self) -> SPXTick | None:
        return self._last_tick

    def is_fresh(self, max_age_seconds: float) -> bool:
        if self._last_tick is None:
            return False
        return (time.time() - self._last_tick.ts) <= max_age_seconds

    async def run_loop(self, stop_event: asyncio.Event) -> None:
        """Background polling loop — caller awaits this concurrently with the runner."""
        while not stop_event.is_set():
            await self.fetch_once()
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.poll_interval)
            except asyncio.TimeoutError:
                pass
