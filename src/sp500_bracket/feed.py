"""Upstream price feed for the bracket strategy.

Default uses Yahoo Finance chart endpoint (free, no auth). Supports two
symbols: a primary "cash" index (^GSPC / ^NDX) that updates only during
NYSE RTH, and a secondary "futures" symbol (ES=F / NQ=F) that quotes
nearly 24/5 and leads the cash index by milliseconds during RTH.

During RTH we use the cash index (Kalshi settles to cash). Outside RTH
or when cash data is stale we fall back to futures. The feed records
both and emits the freshest valid tick.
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
class PriceTick:
    ts: float            # local epoch when fetched
    last: float          # the price we should use
    cash_last: float     # cash index last known (may be stale)
    futures_last: float  # futures last known (may be 0)
    market_state: str    # "REGULAR" | "PRE" | "POST" | "CLOSED" | "UNKNOWN"
    market_time: int     # exchange ts of cash print
    source: str          # "cash" or "futures"


class UpstreamFeed:
    """Polls cash + futures symbols and returns whichever is freshest/valid."""

    def __init__(
        self,
        cash_symbol: str = "^GSPC",
        futures_symbol: str | None = "ES=F",
        poll_interval: float = 5.0,
        futures_to_cash_ratio: float | None = None,
    ):
        self.cash_symbol = cash_symbol
        self.futures_symbol = futures_symbol
        self.poll_interval = poll_interval
        # Optional scaling factor when using futures (e.g. SPX cash ≈ ES * 1.0
        # ignoring fair-value spread). Default 1.0 — the small basis is noise
        # for our hour-scale signals.
        self.futures_to_cash_ratio = futures_to_cash_ratio or 1.0

        self._client = httpx.AsyncClient(timeout=10.0, headers=_HEADERS)
        self._last_cash_ts: float = 0.0
        self._last_cash_price: float = 0.0
        self._last_cash_state: str = "UNKNOWN"
        self._last_cash_market_time: int = 0
        self._last_futures_ts: float = 0.0
        self._last_futures_price: float = 0.0
        self._consecutive_failures: int = 0

    async def close(self) -> None:
        await self._client.aclose()

    async def _fetch_one(self, symbol: str) -> tuple[float, str, int] | None:
        try:
            r = await self._client.get(
                _YAHOO_CHART_URL.format(symbol=symbol),
                params={"interval": "1m", "range": "1d"},
            )
            r.raise_for_status()
            payload = r.json()
            result = (payload.get("chart") or {}).get("result") or []
            if not result:
                return None
            meta = result[0].get("meta") or {}
            last = meta.get("regularMarketPrice")
            if last is None or last <= 0:
                return None
            return float(last), str(meta.get("marketState") or "UNKNOWN"), int(meta.get("regularMarketTime") or 0)
        except Exception as e:  # noqa: BLE001
            if self._consecutive_failures % 5 == 0:
                logger.warning(f"[feed] {symbol} fetch failed: {e!r}")
            return None

    async def fetch_once(self) -> PriceTick | None:
        now = time.time()
        # Cash always tried first; futures only if available.
        cash = await self._fetch_one(self.cash_symbol)
        if cash:
            self._last_cash_ts = now
            self._last_cash_price, self._last_cash_state, self._last_cash_market_time = cash
            self._consecutive_failures = 0
        if self.futures_symbol:
            fut = await self._fetch_one(self.futures_symbol)
            if fut:
                self._last_futures_ts = now
                self._last_futures_price = fut[0] * self.futures_to_cash_ratio

        if not cash and not self._last_cash_price and not self._last_futures_price:
            self._consecutive_failures += 1
            return None

        # Decide which print to use: prefer cash if state is REGULAR and fresh
        # (Kalshi settles to cash close print).
        in_rth = self._last_cash_state in ("REGULAR", "PRE", "POST")
        cash_age = now - self._last_cash_ts if self._last_cash_ts else 1e9
        futures_age = now - self._last_futures_ts if self._last_futures_ts else 1e9

        # Use cash during/right after RTH if reasonably fresh.
        if in_rth and self._last_cash_price > 0 and cash_age < 30.0:
            source, last = "cash", self._last_cash_price
        elif self._last_futures_price > 0 and futures_age < 60.0:
            source, last = "futures", self._last_futures_price
        elif self._last_cash_price > 0:
            source, last = "cash", self._last_cash_price
        else:
            return None

        return PriceTick(
            ts=now,
            last=last,
            cash_last=self._last_cash_price,
            futures_last=self._last_futures_price,
            market_state=self._last_cash_state,
            market_time=self._last_cash_market_time,
            source=source,
        )

    def last_tick(self) -> PriceTick | None:
        if self._last_cash_price <= 0 and self._last_futures_price <= 0:
            return None
        ts = max(self._last_cash_ts, self._last_futures_ts)
        return PriceTick(
            ts=ts,
            last=self._last_cash_price if self._last_cash_price > 0 else self._last_futures_price,
            cash_last=self._last_cash_price,
            futures_last=self._last_futures_price,
            market_state=self._last_cash_state,
            market_time=self._last_cash_market_time,
            source="cash" if self._last_cash_price > 0 else "futures",
        )

    def is_fresh(self, max_age_seconds: float) -> bool:
        ts = max(self._last_cash_ts, self._last_futures_ts)
        if ts == 0:
            return False
        return (time.time() - ts) <= max_age_seconds

    async def run_loop(self, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            await self.fetch_once()
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.poll_interval)
            except asyncio.TimeoutError:
                pass


# Backwards-compat alias from initial commit.
SPXFeed = UpstreamFeed
SPXTick = PriceTick
