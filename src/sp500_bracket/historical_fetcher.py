"""Fetch historical Kalshi candlestick + trade data for hourly events.

The Kalshi public API exposes 1-minute OHLC for yes_bid / yes_ask plus
volume_fp and open_interest_fp per strike per event. We use this to drive
the real-data backtest — no live recorder needed for price replay.

Note: candlesticks are sparse. Only strikes near ATM during the window get
quotes. Strikes far OTM/ITM may return zero candles even when traded
elsewhere in the day. The replay engine treats missing minutes as
unquoted (cannot trade that strike at that minute).
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import httpx
except ImportError:  # pragma: no cover — pure types are still usable
    httpx = None  # type: ignore[assignment]

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging
    logger = logging.getLogger(__name__)


_HEADERS = {"User-Agent": "SPBracketBot/1.0"}
_MAX_PARALLEL = 3              # polite — Kalshi public API rate-limits aggressively
_REQUEST_TIMEOUT = 20.0
_RATE_LIMIT_BACKOFF_BASE = 1.5   # seconds; doubles each consecutive 429
_RATE_LIMIT_BACKOFF_MAX = 30.0
_INTER_EVENT_DELAY = 1.0         # sleep between events in batch fetches


@dataclass
class Candle:
    end_ts: int                # bucket end epoch (seconds)
    yes_bid_open: float = 0.0
    yes_bid_close: float = 0.0
    yes_bid_high: float = 0.0
    yes_bid_low: float = 0.0
    yes_ask_open: float = 0.0
    yes_ask_close: float = 0.0
    yes_ask_high: float = 0.0
    yes_ask_low: float = 0.0
    volume: float = 0.0
    open_interest: float = 0.0
    has_quote: bool = False
    has_trade: bool = False

    @property
    def yes_mid_close(self) -> float:
        if self.yes_bid_close > 0 and self.yes_ask_close > 0:
            return 0.5 * (self.yes_bid_close + self.yes_ask_close)
        return self.yes_ask_close or self.yes_bid_close

    @property
    def no_bid_close(self) -> float:
        # NO_bid = 1 - YES_ask (the symmetric quote on the other side)
        return max(0.0, 1.0 - self.yes_ask_close) if self.yes_ask_close > 0 else 0.0

    @property
    def no_ask_close(self) -> float:
        # NO_ask = 1 - YES_bid
        return max(0.0, 1.0 - self.yes_bid_close) if self.yes_bid_close > 0 else 0.0


@dataclass
class StrikeHistory:
    ticker: str
    floor_strike: float
    result: str = ""                              # "yes" / "no" / ""
    candles: dict[int, Candle] = field(default_factory=dict)  # keyed by end_ts


@dataclass
class EventHistory:
    event_ticker: str
    series_ticker: str
    close_epoch: int
    open_epoch: int
    strikes: dict[str, StrikeHistory] = field(default_factory=dict)  # by ticker
    spx_close_print: float = 0.0                  # filled by aligner


@dataclass
class Trade:
    ts: int
    ticker: str
    side: str                  # "yes" / "no" — taker outcome
    yes_price: float
    no_price: float
    count: float               # contracts


# ---------------------------------------------------------------------------

class KalshiHistoricalClient:
    def __init__(self, base_url: str = "https://api.elections.kalshi.com/trade-api/v2"):
        if httpx is None:
            raise RuntimeError("httpx is required for KalshiHistoricalClient")
        self.base_url = base_url.rstrip("/")
        self._http = httpx.AsyncClient(timeout=_REQUEST_TIMEOUT, headers=_HEADERS)
        self._sem = asyncio.Semaphore(_MAX_PARALLEL)

    async def close(self) -> None:
        await self._http.aclose()

    # ---- event + market enumeration ----

    async def fetch_event_strikes(self, event_ticker: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Return (strike_market_list, event_meta)."""
        url = f"{self.base_url}/markets"
        backoff = _RATE_LIMIT_BACKOFF_BASE
        ms: list[dict[str, Any]] = []
        for attempt in range(5):
            try:
                r = await self._http.get(url, params={"event_ticker": event_ticker, "limit": 200})
                r.raise_for_status()
                ms = r.json().get("markets") or []
                break
            except Exception as e:  # noqa: BLE001
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status == 429 and attempt < 4:
                    ra = float(getattr(e, "response", None).headers.get("Retry-After", 0)) if getattr(e, "response", None) else 0
                    wait = max(ra, min(backoff, _RATE_LIMIT_BACKOFF_MAX))
                    await asyncio.sleep(wait)
                    backoff *= 2
                    continue
                raise
        ev_url = f"{self.base_url}/events/{event_ticker}"
        ev_meta: dict[str, Any] = {}
        try:
            er = await self._http.get(ev_url)
            if er.status_code == 200:
                ev_meta = er.json().get("event") or {}
        except Exception:
            pass
        return ms, ev_meta

    async def list_settled_events(
        self,
        series_ticker: str,
        *,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        url = f"{self.base_url}/events"
        out: list[dict[str, Any]] = []
        cursor = ""
        while True:
            params = {"series_ticker": series_ticker, "status": "settled", "limit": min(limit, 200)}
            if cursor:
                params["cursor"] = cursor
            r = await self._http.get(url, params=params)
            r.raise_for_status()
            data = r.json()
            events = data.get("events") or []
            out.extend(events)
            cursor = data.get("cursor") or ""
            if not cursor or len(out) >= limit:
                break
        return out[:limit]

    # ---- candlestick fetch ----

    async def fetch_candles(
        self,
        *,
        series_ticker: str,
        market_ticker: str,
        start_ts: int,
        end_ts: int,
        period_interval: int = 1,
    ) -> list[Candle]:
        url = f"{self.base_url}/series/{series_ticker}/markets/{market_ticker}/candlesticks"
        backoff = _RATE_LIMIT_BACKOFF_BASE
        for attempt in range(5):
            async with self._sem:
                try:
                    r = await self._http.get(url, params={
                        "start_ts": start_ts,
                        "end_ts": end_ts,
                        "period_interval": period_interval,
                    })
                    r.raise_for_status()
                    raw = r.json().get("candlesticks") or []
                    break
                except Exception as e:  # noqa: BLE001
                    status = getattr(getattr(e, "response", None), "status_code", None)
                    if status in (404, 400):
                        return []
                    if status == 429 and attempt < 4:
                        # Honour Retry-After if present, else exponential backoff.
                        ra = float(getattr(e, "response", None).headers.get("Retry-After", 0)) if getattr(e, "response", None) else 0
                        wait = max(ra, min(backoff, _RATE_LIMIT_BACKOFF_MAX))
                        logger.debug(f"[hist] 429 for {market_ticker}, sleeping {wait:.1f}s")
                        await asyncio.sleep(wait)
                        backoff *= 2
                        continue
                    raise
        else:
            return []
        out: list[Candle] = []
        for c in raw:
            yb = c.get("yes_bid") or {}
            ya = c.get("yes_ask") or {}
            cand = Candle(
                end_ts=int(c.get("end_period_ts") or 0),
                yes_bid_open=_float(yb.get("open_dollars")),
                yes_bid_close=_float(yb.get("close_dollars")),
                yes_bid_high=_float(yb.get("high_dollars")),
                yes_bid_low=_float(yb.get("low_dollars")),
                yes_ask_open=_float(ya.get("open_dollars")),
                yes_ask_close=_float(ya.get("close_dollars")),
                yes_ask_high=_float(ya.get("high_dollars")),
                yes_ask_low=_float(ya.get("low_dollars")),
                volume=_float(c.get("volume_fp")),
                open_interest=_float(c.get("open_interest_fp")),
            )
            cand.has_quote = cand.yes_bid_close > 0 or cand.yes_ask_close > 0
            cand.has_trade = cand.volume > 0
            out.append(cand)
        out.sort(key=lambda x: x.end_ts)
        return out

    # ---- trade tape (recent) ----

    async def fetch_trades(self, *, market_ticker: str, limit: int = 1000) -> list[Trade]:
        url = f"{self.base_url}/markets/trades"
        out: list[Trade] = []
        cursor = ""
        # Kalshi paginates; pull until we have `limit` or no more.
        while len(out) < limit:
            params: dict[str, Any] = {"ticker": market_ticker, "limit": min(limit - len(out), 1000)}
            if cursor:
                params["cursor"] = cursor
            try:
                r = await self._http.get(url, params=params)
                r.raise_for_status()
            except Exception:  # noqa: BLE001
                break
            data = r.json()
            for t in data.get("trades") or []:
                ts = _iso_to_epoch(t.get("created_time") or "")
                out.append(Trade(
                    ts=ts,
                    ticker=t.get("ticker", ""),
                    side=t.get("taker_outcome_side", ""),
                    yes_price=_float(t.get("yes_price_dollars")),
                    no_price=_float(t.get("no_price_dollars")),
                    count=_float(t.get("count_fp")),
                ))
            cursor = data.get("cursor") or ""
            if not cursor:
                break
        return out

    # ---- top-level: snapshot a whole event ----

    async def snapshot_event(
        self,
        event_ticker: str,
        series_ticker: str,
        *,
        window_minutes: int = 60,
        include_trades: bool = False,
    ) -> EventHistory:
        """Fetch candlesticks for every strike across the event window."""
        markets, ev_meta = await self.fetch_event_strikes(event_ticker)
        if not markets:
            return EventHistory(event_ticker=event_ticker, series_ticker=series_ticker, close_epoch=0, open_epoch=0)
        # Determine window from event meta or first market.
        close_iso = ev_meta.get("close_time") or markets[0].get("close_time")
        close_epoch = _iso_to_epoch(close_iso) if close_iso else 0
        open_epoch = close_epoch - window_minutes * 60 if close_epoch else 0

        history = EventHistory(
            event_ticker=event_ticker,
            series_ticker=series_ticker,
            close_epoch=close_epoch,
            open_epoch=open_epoch,
        )

        async def _pull(m: dict[str, Any]) -> None:
            ticker = m.get("ticker") or ""
            floor = float(m.get("floor_strike") or 0.0)
            sh = StrikeHistory(ticker=ticker, floor_strike=floor, result=m.get("result") or "")
            candles = await self.fetch_candles(
                series_ticker=series_ticker,
                market_ticker=ticker,
                start_ts=open_epoch,
                end_ts=close_epoch,
            )
            for c in candles:
                sh.candles[c.end_ts] = c
            history.strikes[ticker] = sh

        await asyncio.gather(*(_pull(m) for m in markets))
        return history


# ---------------------------------------------------------------------------
# helpers

def _float(v: Any) -> float:
    if v is None or v == "":
        return 0.0
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _iso_to_epoch(s: str) -> int:
    if not s:
        return 0
    from datetime import datetime, timezone
    try:
        s2 = s.replace("Z", "+00:00")
        dt = datetime.fromisoformat(s2)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Disk persistence — useful to cache snapshots locally so a backtest sweep
# doesn't re-hit Kalshi every time.

def save_event_history(history: EventHistory, dir_path: str | Path) -> Path:
    p = Path(dir_path)
    p.mkdir(parents=True, exist_ok=True)
    out = p / f"{history.event_ticker}.json"
    payload = {
        "event_ticker": history.event_ticker,
        "series_ticker": history.series_ticker,
        "close_epoch": history.close_epoch,
        "open_epoch": history.open_epoch,
        "spx_close_print": history.spx_close_print,
        "strikes": [
            {
                "ticker": sh.ticker,
                "floor_strike": sh.floor_strike,
                "result": sh.result,
                "candles": [
                    {
                        "end_ts": c.end_ts,
                        "yb_open": c.yes_bid_open, "yb_close": c.yes_bid_close,
                        "yb_high": c.yes_bid_high, "yb_low": c.yes_bid_low,
                        "ya_open": c.yes_ask_open, "ya_close": c.yes_ask_close,
                        "ya_high": c.yes_ask_high, "ya_low": c.yes_ask_low,
                        "vol": c.volume, "oi": c.open_interest,
                    }
                    for c in sh.candles.values()
                ],
            }
            for sh in history.strikes.values()
        ],
    }
    with open(out, "w") as f:
        json.dump(payload, f, indent=1)
    return out


def load_event_history(file_path: str | Path) -> EventHistory:
    with open(file_path) as f:
        d = json.load(f)
    history = EventHistory(
        event_ticker=d["event_ticker"],
        series_ticker=d["series_ticker"],
        close_epoch=int(d.get("close_epoch") or 0),
        open_epoch=int(d.get("open_epoch") or 0),
        spx_close_print=float(d.get("spx_close_print") or 0.0),
    )
    for s in d.get("strikes", []):
        sh = StrikeHistory(
            ticker=s["ticker"],
            floor_strike=float(s.get("floor_strike") or 0.0),
            result=s.get("result") or "",
        )
        for c in s.get("candles", []):
            cand = Candle(
                end_ts=int(c["end_ts"]),
                yes_bid_open=c.get("yb_open", 0.0), yes_bid_close=c.get("yb_close", 0.0),
                yes_bid_high=c.get("yb_high", 0.0), yes_bid_low=c.get("yb_low", 0.0),
                yes_ask_open=c.get("ya_open", 0.0), yes_ask_close=c.get("ya_close", 0.0),
                yes_ask_high=c.get("ya_high", 0.0), yes_ask_low=c.get("ya_low", 0.0),
                volume=c.get("vol", 0.0), open_interest=c.get("oi", 0.0),
            )
            cand.has_quote = cand.yes_bid_close > 0 or cand.yes_ask_close > 0
            cand.has_trade = cand.volume > 0
            sh.candles[cand.end_ts] = cand
        history.strikes[sh.ticker] = sh
    return history
