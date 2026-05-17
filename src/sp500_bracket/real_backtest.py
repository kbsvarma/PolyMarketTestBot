"""Real-data backtest engine.

Replays the actual SPSignalEvaluator and PaperBracketExecutor against
historical Kalshi candlesticks + Yahoo SPX 1-min bars. Unlike the
GBM-implied backtest in backtest.py, this uses the **actual YES bid/ask
prices the bot would have seen each minute** plus the real SPX print
trajectory for direction, time-gate, and lag-gap calibration.

Replay step (one event):
  1. Pull EventHistory (all strikes' 1-min candles) from cache or live API.
  2. Pull 1-min SPX bars covering the event window.
  3. Walk forward minute-by-minute:
     - Tick the executor (Phase 2 arming + hard exit + time stop)
     - At each minute, compute the ATM strike from the SPX print,
       synthesize a Strike snapshot from that minute's candle, run
       signal.evaluate(); if fired, executor.on_signal
  4. At window close, executor.on_window_close(spx_close) settles all.
  5. Return list of BracketPositions + summary stats.

IMPORTANT FIDELITY NOTE — NO-side synthesis:
  Kalshi's candlestick endpoint only returns YES bid/ask (OHLC). We
  synthesise the NO side as NO_ask = 1 - YES_bid and NO_bid = 1 - YES_ask.
  Within a single minute that means YES_ask + NO_ask = 1 + spread, so the
  bracket-cost gate (which requires combined cost < ~$1) cannot pass on
  same-minute snapshots. The real edge comes from intra-minute time-
  divergence between the YES and NO orderbooks, which candlesticks
  collapse. To backtest bracket cost accurately, run the live recorder
  in recorder.py — it captures separate YES/NO orderbook depth at
  3-second resolution. Use this real_backtest for: signal direction
  accuracy, time-gate calibration, single-leg PnL, and entry-window
  distribution analysis.
"""
from __future__ import annotations

import asyncio
import math
import statistics
import time as _time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Sequence
from zoneinfo import ZoneInfo

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging
    logger = logging.getLogger(__name__)

from src.sp500_bracket.config import SPBracketConfig
from src.sp500_bracket.types import Bar
from src.sp500_bracket.executor import PaperBracketExecutor, Phase
from src.sp500_bracket.historical_fetcher import (
    Candle,
    EventHistory,
    KalshiHistoricalClient,
    StrikeHistory,
    load_event_history,
    save_event_history,
)
from src.sp500_bracket.signal import SPSignalEvaluator
from src.sp500_bracket.types import Strike, pick_atm_strike


_NY = ZoneInfo("America/New_York")


@dataclass
class EventReplayResult:
    event_ticker: str
    open_epoch: int
    close_epoch: int
    spx_open: float
    spx_close: float
    signals_fired: int = 0
    brackets_locked: int = 0
    hard_exits: int = 0
    time_stops: int = 0
    settled: int = 0
    pnl_per_contract: float = 0.0
    total_pnl: float = 0.0
    rejection_reasons: dict[str, int] = field(default_factory=dict)
    positions: list[dict] = field(default_factory=list)


@dataclass
class RealBacktestSummary:
    lane: str
    events_total: int
    events_with_signal: int
    signals_fired: int
    brackets_locked: int
    hard_exits: int
    time_stops: int
    settled: int
    win_rate: float
    avg_pnl_per_contract: float
    median_pnl_per_contract: float
    total_pnl_per_contract: float
    per_hour_win_rate: dict[str, float]
    per_hour_count: dict[str, int]
    rejection_histogram: dict[str, int]


# ---------------------------------------------------------------------------

def _strike_from_candle(ticker: str, floor: float, candle: Candle) -> Strike:
    """Synthesize a runtime Strike snapshot from a 1-min candle close."""
    yes_ask = candle.yes_ask_close
    yes_bid = candle.yes_bid_close
    # NO is the synthetic other side: NO_ask = 1 - YES_bid; NO_bid = 1 - YES_ask.
    no_ask = max(0.0, 1.0 - yes_bid) if yes_bid > 0 else 0.0
    no_bid = max(0.0, 1.0 - yes_ask) if yes_ask > 0 else 0.0
    return Strike(
        ticker=ticker,
        floor_strike=floor,
        yes_bid=yes_bid,
        yes_ask=yes_ask,
        no_bid=no_bid,
        no_ask=no_ask,
        yes_bid_size=0,
        yes_ask_size=0,
        no_bid_size=0,
        no_ask_size=0,
        last_fetched=float(candle.end_ts),
    )


def _build_strikes_for_minute(history: EventHistory, minute_ts: int) -> list[Strike]:
    """Return synthetic Strikes for every event strike that had a quote at minute_ts."""
    out: list[Strike] = []
    for sh in history.strikes.values():
        candle = sh.candles.get(minute_ts)
        if candle is None or not candle.has_quote:
            continue
        out.append(_strike_from_candle(sh.ticker, sh.floor_strike, candle))
    return out


def _spx_close_for_event(bars: list[Bar], close_epoch: int) -> float:
    """Find the SPX close print at (or just before) the event close."""
    if not bars:
        return 0.0
    last_ok = bars[0].close
    for b in bars:
        if b.epoch <= close_epoch:
            last_ok = b.close
        else:
            break
    return last_ok


def _bars_in_window(bars: list[Bar], open_epoch: int, close_epoch: int) -> list[Bar]:
    return [b for b in bars if open_epoch <= b.epoch <= close_epoch]


def _spx_open_for_event(window_bars: list[Bar], fallback: float) -> float:
    return window_bars[0].close if window_bars else fallback


# ---------------------------------------------------------------------------

def replay_event(
    history: EventHistory,
    spx_bars: list[Bar],
    cfg: SPBracketConfig,
    *,
    per_second_vol: float | None = None,
) -> EventReplayResult:
    """Replay one event end-to-end. Returns EventReplayResult + populates the
    executor's audit log."""
    window_bars = _bars_in_window(spx_bars, history.open_epoch, history.close_epoch)
    if not window_bars:
        return EventReplayResult(
            event_ticker=history.event_ticker,
            open_epoch=history.open_epoch,
            close_epoch=history.close_epoch,
            spx_open=0.0, spx_close=0.0,
        )
    spx_open = _spx_open_for_event(window_bars, fallback=0.0)
    spx_close = _spx_close_for_event(spx_bars, history.close_epoch)

    # Spin up a fresh evaluator + executor per event so state is isolated.
    evaluator = SPSignalEvaluator(cfg, per_second_vol=per_second_vol)
    evaluator.on_window_open(history.open_epoch, history.close_epoch, spx_open)
    executor = PaperBracketExecutor(cfg)

    rejections: dict[str, int] = {}

    # Walk minute-by-minute from open to close.
    minute_ts = history.open_epoch + 60
    while minute_ts <= history.close_epoch:
        # SPX print for this minute (interpolate by taking the bar at or just before).
        spx_now = next(
            (b.close for b in reversed(window_bars) if b.epoch <= minute_ts),
            spx_open,
        )

        # Snapshot ladder available *this* minute.
        ladder = _build_strikes_for_minute(history, minute_ts)
        atm = pick_atm_strike(ladder, spx_now) if ladder else None

        # Tick executor (Phase 2 arm + exits) for ANY open positions whose
        # strike has a quote in this minute.
        for sh in history.strikes.values():
            candle = sh.candles.get(minute_ts)
            if candle is None or not candle.has_quote:
                continue
            executor.on_market_update(
                _strike_from_candle(sh.ticker, sh.floor_strike, candle),
                now_epoch=minute_ts,
                spx_now=spx_now,
            )

        # Try to fire a new signal on the ATM strike.
        if atm is not None and not executor.has_open_bracket_for_strike(atm.ticker):
            sig = evaluator.evaluate(spx_now, atm, now_epoch=float(minute_ts))
            rejections[sig.reason] = rejections.get(sig.reason, 0) + 1
            if sig.fired:
                executor.on_signal(sig)
        else:
            rejections["NO_ATM_QUOTE"] = rejections.get("NO_ATM_QUOTE", 0) + 1

        minute_ts += 60

    # Settle at window close.
    executor.on_window_close(spx_close, now_epoch=float(history.close_epoch))

    positions = executor.positions()
    settled = [p for p in positions if p.phase == Phase.SETTLED]
    locked = [p for p in positions if p.p2_fill_price > 0]
    hard_exits = sum(1 for p in positions if p.exit_reason.startswith("HARD_EXIT"))
    time_stops = sum(1 for p in positions if p.exit_reason.startswith("TIME_STOP"))

    total = sum(p.pnl for p in settled)
    contracts = sum(max(p.contracts, 1) for p in settled) or 1

    return EventReplayResult(
        event_ticker=history.event_ticker,
        open_epoch=history.open_epoch,
        close_epoch=history.close_epoch,
        spx_open=spx_open,
        spx_close=spx_close,
        signals_fired=len(positions),
        brackets_locked=len(locked),
        hard_exits=hard_exits,
        time_stops=time_stops,
        settled=len(settled),
        pnl_per_contract=round(total / contracts, 4) if contracts else 0.0,
        total_pnl=round(total, 4),
        rejection_reasons=rejections,
        positions=[
            {
                "bracket_id": p.bracket_id,
                "strike": p.strike_ticker,
                "floor_strike": p.floor_strike,
                "momentum_side": p.momentum_side,
                "p1_price": p.p1_fill_price,
                "p2_price": p.p2_fill_price,
                "exit_price": p.exit_price,
                "exit_reason": p.exit_reason,
                "settled_yes_payoff": p.settled_yes_payoff,
                "pnl_total": p.pnl,
                "contracts": p.contracts,
                "phase": p.phase.value,
                "notes": p.notes,
            }
            for p in positions
        ],
    )


# ---------------------------------------------------------------------------

async def run_real_backtest(
    cfg: SPBracketConfig,
    *,
    events_limit: int = 30,
    cache_dir: str | Path = "data/historical_cache",
    use_cache: bool = True,
) -> tuple[list[EventReplayResult], RealBacktestSummary]:
    """Top-level entry point for the real-data backtest."""
    cache_path = Path(cache_dir) / cfg.lane
    cache_path.mkdir(parents=True, exist_ok=True)

    # Lazy import — pulls in httpx, only needed for online runs.
    from src.sp500_bracket.backtest import fetch_bars, compute_realized_vol_per_sec

    client = KalshiHistoricalClient(cfg.kalshi_base_url)
    try:
        logger.info(f"[real_bt:{cfg.lane}] listing settled events for {cfg.series_ticker}")
        events_meta = await client.list_settled_events(cfg.series_ticker, limit=events_limit)
        logger.info(f"[real_bt:{cfg.lane}] {len(events_meta)} settled events")

        # SPX bars cover the whole window — fetch once (Yahoo cap 5d 1-min).
        spx_bars = await fetch_bars(cfg.spx_symbol, days=5)
        if not spx_bars:
            logger.warning(f"[real_bt:{cfg.lane}] no SPX bars from Yahoo — cannot replay")
            return [], _empty_summary(cfg)
        per_sec_vol = compute_realized_vol_per_sec(spx_bars)
        logger.info(f"[real_bt:{cfg.lane}] vol/sec={per_sec_vol:.8f} over {len(spx_bars)} bars")

        results: list[EventReplayResult] = []
        for i, ev in enumerate(events_meta):
            ev_ticker = ev.get("event_ticker") or ""
            cache_file = cache_path / f"{ev_ticker}.json"
            try:
                if use_cache and cache_file.exists():
                    history = load_event_history(cache_file)
                else:
                    # Polite delay between live event fetches to avoid 429s.
                    if i > 0:
                        await asyncio.sleep(1.0)
                    history = await client.snapshot_event(
                        ev_ticker, cfg.series_ticker, window_minutes=cfg.window_minutes,
                    )
                    if history.strikes:
                        save_event_history(history, cache_path)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[real_bt:{cfg.lane}] skip {ev_ticker}: {e!r}")
                continue
            if not history.strikes or history.close_epoch <= 0:
                continue
            # Skip events outside our SPX bar coverage.
            if history.close_epoch < spx_bars[0].epoch or history.open_epoch > spx_bars[-1].epoch:
                continue
            result = replay_event(history, spx_bars, cfg, per_second_vol=per_sec_vol)
            results.append(result)

        summary = _summarise(results, cfg)
        return results, summary
    finally:
        await client.close()


def _empty_summary(cfg: SPBracketConfig) -> RealBacktestSummary:
    return RealBacktestSummary(
        lane=cfg.lane,
        events_total=0,
        events_with_signal=0,
        signals_fired=0,
        brackets_locked=0,
        hard_exits=0,
        time_stops=0,
        settled=0,
        win_rate=0.0,
        avg_pnl_per_contract=0.0,
        median_pnl_per_contract=0.0,
        total_pnl_per_contract=0.0,
        per_hour_win_rate={},
        per_hour_count={},
        rejection_histogram={},
    )


def _summarise(results: Sequence[EventReplayResult], cfg: SPBracketConfig) -> RealBacktestSummary:
    if not results:
        return _empty_summary(cfg)
    signals = sum(r.signals_fired for r in results)
    locked = sum(r.brackets_locked for r in results)
    hard_exits = sum(r.hard_exits for r in results)
    time_stops = sum(r.time_stops for r in results)
    settled = sum(r.settled for r in results)
    pnls = [r.pnl_per_contract for r in results if r.signals_fired > 0]
    wins = sum(1 for r in results if r.pnl_per_contract > 0)

    # Per-hour breakdown.
    per_hour_pnl: dict[str, list[float]] = {}
    per_hour_count: dict[str, int] = {}
    for r in results:
        if r.signals_fired == 0:
            continue
        dt = datetime.fromtimestamp(r.close_epoch, tz=_NY)
        key = f"{dt.hour:02d}:00"
        per_hour_pnl.setdefault(key, []).append(r.pnl_per_contract)
        per_hour_count[key] = per_hour_count.get(key, 0) + 1
    per_hour_wr = {
        k: round(sum(1 for v in vs if v > 0) / len(vs), 3) for k, vs in per_hour_pnl.items()
    }

    rej_hist: dict[str, int] = {}
    for r in results:
        for k, v in r.rejection_reasons.items():
            rej_hist[k] = rej_hist.get(k, 0) + v

    return RealBacktestSummary(
        lane=cfg.lane,
        events_total=len(results),
        events_with_signal=sum(1 for r in results if r.signals_fired > 0),
        signals_fired=signals,
        brackets_locked=locked,
        hard_exits=hard_exits,
        time_stops=time_stops,
        settled=settled,
        win_rate=round(wins / max(len(pnls), 1), 3) if pnls else 0.0,
        avg_pnl_per_contract=round(statistics.mean(pnls), 4) if pnls else 0.0,
        median_pnl_per_contract=round(statistics.median(pnls), 4) if pnls else 0.0,
        total_pnl_per_contract=round(sum(pnls), 4) if pnls else 0.0,
        per_hour_win_rate=per_hour_wr,
        per_hour_count=per_hour_count,
        rejection_histogram=rej_hist,
    )
