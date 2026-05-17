"""Live market-data recorder.

Captures the things candlesticks DON'T give us:
  - Sub-minute orderbook snapshots (for execution-realism backtests)
  - Full orderbook depth (yes/no bid ladders, not just top of book)
  - Trade tape (continuous; candlesticks only show 1-min aggregates)
  - Upstream price aligned to the same timestamps

Designed to run alongside the live bot on Lightsail without touching the
trading state. Polls Kalshi public endpoints at a configurable interval.

Output (one file per lane per UTC day):
  data/recorder/<lane>_<YYYYMMDD>.jsonl

Each line is one of:
  {"kind":"book", "ts":..., "lane":..., "event":..., "snapshots":[{ticker, floor, yes_bid, ...}]}
  {"kind":"trade", "ts":..., "lane":..., "ticker":..., "yes_price":..., "no_price":..., "side":..., "count":...}
  {"kind":"upstream", "ts":..., "lane":..., "symbol":..., "cash":..., "futures":..., "source":...}
  {"kind":"settle", "ts":..., "lane":..., "event":..., "spx_close":..., "strike_results":{...}}
"""
from __future__ import annotations

import asyncio
import json
import signal as signal_mod
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import httpx
except ImportError:  # pragma: no cover — sink class is still usable
    httpx = None  # type: ignore[assignment]

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging
    logger = logging.getLogger(__name__)

from src.sp500_bracket.config import SPBracketConfig, make_nasdaq_config
from src.sp500_bracket.feed import UpstreamFeed
from src.sp500_bracket.market_discovery import KalshiMarketClient
from src.sp500_bracket.types import pick_atm_strike


@dataclass
class RecorderConfig:
    lane: str
    series_ticker: str
    kalshi_base_url: str
    spx_symbol: str
    futures_symbol: str | None
    output_dir: str = "data/recorder"

    poll_interval_sec: float = 3.0
    # How many strikes around ATM to record full orderbook depth for.
    atm_neighbours: int = 4
    # How many recent trades to snapshot per poll (deduped by trade_id).
    trade_pull_per_strike: int = 50
    # Upstream feed polled at this interval.
    upstream_poll_interval: float = 5.0


def make_recorder_config_for_lane(cfg: SPBracketConfig, output_dir: str = "data/recorder") -> RecorderConfig:
    return RecorderConfig(
        lane=cfg.lane,
        series_ticker=cfg.series_ticker,
        kalshi_base_url=cfg.kalshi_base_url,
        spx_symbol=cfg.spx_symbol,
        futures_symbol=cfg.futures_symbol,
        output_dir=output_dir,
        upstream_poll_interval=cfg.feed_poll_seconds,
    )


# ---------------------------------------------------------------------------

class JSONLSink:
    """Daily-rotated JSONL writer. Opens lazily on first write."""

    def __init__(self, output_dir: str | Path, lane: str):
        self.output_dir = Path(output_dir)
        self.lane = lane
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._fh: Any = None
        self._fh_date: str = ""

    def _current_path(self) -> Path:
        d = datetime.now(timezone.utc).strftime("%Y%m%d")
        return self.output_dir / f"{self.lane}_{d}.jsonl"

    def _ensure_open(self) -> None:
        d = datetime.now(timezone.utc).strftime("%Y%m%d")
        if self._fh is None or d != self._fh_date:
            if self._fh is not None:
                try:
                    self._fh.close()
                except Exception:  # noqa: BLE001
                    pass
            path = self._current_path()
            self._fh = open(path, "a", buffering=1)  # line-buffered
            self._fh_date = d
            logger.info(f"[recorder:{self.lane}] writing {path}")

    def write(self, record: dict) -> None:
        self._ensure_open()
        assert self._fh is not None
        self._fh.write(json.dumps(record) + "\n")

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:  # noqa: BLE001
                pass
            self._fh = None


# ---------------------------------------------------------------------------

class MarketDataRecorder:
    def __init__(self, cfg: RecorderConfig):
        if httpx is None:
            raise RuntimeError("httpx is required for MarketDataRecorder")
        self.cfg = cfg
        self.feed = UpstreamFeed(
            cash_symbol=cfg.spx_symbol,
            futures_symbol=cfg.futures_symbol,
            poll_interval=cfg.upstream_poll_interval,
        )
        self.kalshi = KalshiMarketClient(cfg.kalshi_base_url, cfg.series_ticker)
        self.sink = JSONLSink(cfg.output_dir, cfg.lane)
        self._stop = asyncio.Event()
        self._http = httpx.AsyncClient(
            timeout=15.0, headers={"User-Agent": "SPBracketRecorder/1.0"}
        )
        # Per-event state.
        self._current_event: str = ""
        self._current_event_close: int = 0
        self._seen_trade_ids: set[str] = set()
        # Trim seen-ids periodically to keep memory bounded.
        self._last_trim: float = time.time()

    async def close(self) -> None:
        self._stop.set()
        await self.feed.close()
        await self.kalshi.close()
        await self._http.aclose()
        self.sink.close()

    async def run(self) -> None:
        feed_task = asyncio.create_task(self.feed.run_loop(self._stop))
        try:
            await self.feed.fetch_once()
            while not self._stop.is_set():
                try:
                    await self._tick()
                except Exception as e:  # noqa: BLE001
                    logger.exception(f"[recorder:{self.cfg.lane}] tick error: {e!r}")
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=self.cfg.poll_interval_sec)
                except asyncio.TimeoutError:
                    pass
        finally:
            self._stop.set()
            await feed_task

    # ---- per-tick ----

    async def _tick(self) -> None:
        now = time.time()
        # Log upstream price.
        tick = self.feed.last_tick()
        if tick is not None:
            self.sink.write({
                "kind": "upstream",
                "ts": tick.ts,
                "lane": self.cfg.lane,
                "symbol": self.cfg.spx_symbol,
                "cash": tick.cash_last,
                "futures": tick.futures_last,
                "source": tick.source,
                "market_state": tick.market_state,
            })

        # Discover the active event.
        events = await self.kalshi.fetch_open_events()
        active = next((e for e in events if e.close_time_epoch > now), None)

        # If the prior event has just closed, settle-snapshot it.
        if self._current_event and (active is None or active.event_ticker != self._current_event):
            await self._record_settlement(self._current_event)
            self._current_event = ""
            self._seen_trade_ids.clear()

        if active is None:
            return
        if active.event_ticker != self._current_event:
            self._current_event = active.event_ticker
            self._current_event_close = active.close_time_epoch

        # Fetch all strikes — we only deep-snapshot the ATM-neighbour set
        # but record top-of-book for every strike (cheap and useful for arb).
        strikes = await self.kalshi.fetch_strikes(active.event_ticker)
        if not strikes:
            return
        spx = tick.last if tick else 0.0
        # Top-of-book snapshot for every strike.
        tob = [{
            "ticker": s.ticker,
            "floor": s.floor_strike,
            "yes_bid": s.yes_bid, "yes_ask": s.yes_ask,
            "no_bid": s.no_bid, "no_ask": s.no_ask,
            "yes_bid_size": s.yes_bid_size, "yes_ask_size": s.yes_ask_size,
            "no_bid_size": s.no_bid_size, "no_ask_size": s.no_ask_size,
        } for s in strikes]
        self.sink.write({
            "kind": "book_tob",
            "ts": now,
            "lane": self.cfg.lane,
            "event": active.event_ticker,
            "spx": spx,
            "strikes": tob,
        })

        # Pick ATM ± N neighbours; pull full orderbook depth + trades for those.
        atm = pick_atm_strike(strikes, spx) if spx > 0 else None
        if atm is None:
            return
        atm_idx = strikes.index(atm)
        lo = max(0, atm_idx - self.cfg.atm_neighbours)
        hi = min(len(strikes), atm_idx + self.cfg.atm_neighbours + 1)
        neighbours = strikes[lo:hi]
        await asyncio.gather(
            *(self._record_depth(s.ticker, active.event_ticker, now) for s in neighbours),
            *(self._record_trades(s.ticker, active.event_ticker, now) for s in neighbours),
        )

        # Trim trade-id memory hourly.
        if now - self._last_trim > 3600 and len(self._seen_trade_ids) > 5000:
            self._seen_trade_ids.clear()
            self._last_trim = now

    async def _record_depth(self, ticker: str, event: str, now: float) -> None:
        try:
            ob = await self.kalshi.fetch_orderbook(ticker)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[recorder:{self.cfg.lane}] orderbook fetch failed for {ticker}: {e!r}")
            return
        # Kalshi returns either {"orderbook":{...}} or {"orderbook_fp":{...}} depending on
        # endpoint version. Capture whatever shape we see.
        payload = ob.get("orderbook") or ob.get("orderbook_fp") or ob
        self.sink.write({
            "kind": "book_depth",
            "ts": now,
            "lane": self.cfg.lane,
            "event": event,
            "ticker": ticker,
            "raw": payload,
        })

    async def _record_trades(self, ticker: str, event: str, now: float) -> None:
        url = f"{self.cfg.kalshi_base_url.rstrip('/')}/markets/trades"
        try:
            r = await self._http.get(url, params={"ticker": ticker, "limit": self.cfg.trade_pull_per_strike})
            r.raise_for_status()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[recorder:{self.cfg.lane}] trades fetch failed for {ticker}: {e!r}")
            return
        trades = (r.json() or {}).get("trades") or []
        for t in trades:
            tid = t.get("trade_id") or ""
            if not tid or tid in self._seen_trade_ids:
                continue
            self._seen_trade_ids.add(tid)
            self.sink.write({
                "kind": "trade",
                "ts": now,
                "trade_id": tid,
                "trade_time": t.get("created_time"),
                "lane": self.cfg.lane,
                "event": event,
                "ticker": ticker,
                "side": t.get("taker_outcome_side"),
                "yes_price": _to_float(t.get("yes_price_dollars")),
                "no_price": _to_float(t.get("no_price_dollars")),
                "count": _to_float(t.get("count_fp")),
                "taker_book_side": t.get("taker_book_side"),
            })

    async def _record_settlement(self, event_ticker: str) -> None:
        try:
            strikes = await self.kalshi.fetch_strikes(event_ticker)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[recorder:{self.cfg.lane}] settle fetch failed for {event_ticker}: {e!r}")
            return
        results = {s.ticker: {"floor": s.floor_strike} for s in strikes}
        # Re-fetch markets to get the result field (yes/no).
        try:
            r = await self._http.get(
                f"{self.cfg.kalshi_base_url.rstrip('/')}/markets",
                params={"event_ticker": event_ticker, "limit": 200},
            )
            r.raise_for_status()
            ms = r.json().get("markets") or []
            for m in ms:
                t = m.get("ticker")
                if t in results:
                    results[t]["result"] = m.get("result") or ""
        except Exception:  # noqa: BLE001
            pass
        self.sink.write({
            "kind": "settle",
            "ts": time.time(),
            "lane": self.cfg.lane,
            "event": event_ticker,
            "strike_results": results,
        })


# ---------------------------------------------------------------------------

def _to_float(v: Any) -> float:
    if v is None or v == "":
        return 0.0
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


# ---------------------------------------------------------------------------

class MultiLaneRecorderOrchestrator:
    def __init__(self, recorders: list[MarketDataRecorder]):
        self.recorders = recorders

    async def run(self) -> None:
        tasks = [asyncio.create_task(r.run(), name=f"recorder:{r.cfg.lane}") for r in self.recorders]
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            for t in tasks:
                t.cancel()
            raise

    async def close(self) -> None:
        for r in self.recorders:
            await r.close()
