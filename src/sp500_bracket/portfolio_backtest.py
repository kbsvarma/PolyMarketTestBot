"""Backtest for the distributional-portfolio strategy.

Same data path as real_backtest.py — uses cached Kalshi candlesticks +
Yahoo SPX bars — but drives PortfolioSignalEvaluator + PortfolioExecutor
instead of the bracket signal/executor. Reports per-event PnL, gross
notional, edge captured, and a side-by-side comparison vs the single-
ATM bracket strategy on the same events.
"""
from __future__ import annotations

import asyncio
import statistics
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
from src.sp500_bracket.historical_fetcher import (
    EventHistory,
    KalshiHistoricalClient,
    load_event_history,
    save_event_history,
)
from src.sp500_bracket.portfolio_executor import PortfolioExecutor, PortfolioPhase
from src.sp500_bracket.portfolio_signal import PortfolioSignalEvaluator
from src.sp500_bracket.real_backtest import (
    _build_strikes_for_minute,
    _bars_in_window,
    _spx_close_for_event,
    _spx_open_for_event,
    replay_event as bracket_replay_event,
)
from src.sp500_bracket.types import Bar


_NY = ZoneInfo("America/New_York")


@dataclass
class PortfolioEventResult:
    event_ticker: str
    open_epoch: int
    close_epoch: int
    spx_open: float
    spx_close: float
    positions_opened: int = 0
    contracts_total: int = 0
    gross_notional: float = 0.0
    pnl_total: float = 0.0
    pnl_per_contract: float = 0.0
    wins: int = 0
    losses: int = 0
    avg_edge_captured: float = 0.0
    positions: list[dict] = field(default_factory=list)


@dataclass
class PortfolioBacktestSummary:
    lane: str
    events_total: int
    events_with_position: int
    positions_total: int
    contracts_total: int
    gross_notional_total: float
    pnl_total: float
    pnl_per_contract_avg: float
    pnl_per_event_avg: float
    win_rate: float
    avg_edge_captured: float
    per_hour_pnl: dict[str, float]


@dataclass
class ComparisonRow:
    event_ticker: str
    bracket_signals: int
    bracket_pnl: float
    portfolio_positions: int
    portfolio_pnl: float
    portfolio_gross: float


# ---------------------------------------------------------------------------

def replay_portfolio_event(
    history: EventHistory,
    spx_bars: list[Bar],
    cfg: SPBracketConfig,
    *,
    per_second_vol: float | None = None,
) -> PortfolioEventResult:
    window_bars = _bars_in_window(spx_bars, history.open_epoch, history.close_epoch)
    if not window_bars:
        return PortfolioEventResult(
            event_ticker=history.event_ticker,
            open_epoch=history.open_epoch,
            close_epoch=history.close_epoch,
            spx_open=0, spx_close=0,
        )
    spx_open = _spx_open_for_event(window_bars, fallback=0.0)
    spx_close = _spx_close_for_event(spx_bars, history.close_epoch)

    evaluator = PortfolioSignalEvaluator(cfg)
    if per_second_vol is not None:
        evaluator.update_per_second_vol(per_second_vol)
    executor = PortfolioExecutor(cfg)

    # Walk minute by minute.
    minute_ts = history.open_epoch + 60
    while minute_ts <= history.close_epoch:
        spx_now = next(
            (b.close for b in reversed(window_bars) if b.epoch <= minute_ts),
            spx_open,
        )
        ladder = _build_strikes_for_minute(history, minute_ts)
        if ladder:
            sig = evaluator.evaluate(
                ladder=ladder,
                spx_now=spx_now,
                window_close_epoch=history.close_epoch,
                now_epoch=float(minute_ts),
            )
            if sig.chosen:
                executor.on_signal(sig, event_ticker=history.event_ticker)
        minute_ts += 60

    # Settle all at window close.
    executor.on_window_close(spx_close, now_epoch=float(history.close_epoch),
                             event_ticker=history.event_ticker)

    positions = executor.positions()
    settled = [p for p in positions if p.phase == PortfolioPhase.SETTLED]
    contracts = sum(p.contracts for p in settled)
    gross = sum(p.contracts * p.fill_price for p in settled)
    pnl = sum(p.pnl for p in settled)
    wins = sum(1 for p in settled if p.pnl > 0)
    losses = sum(1 for p in settled if p.pnl < 0)
    avg_edge = (statistics.mean(p.edge_at_entry for p in settled) if settled else 0.0)

    return PortfolioEventResult(
        event_ticker=history.event_ticker,
        open_epoch=history.open_epoch,
        close_epoch=history.close_epoch,
        spx_open=spx_open,
        spx_close=spx_close,
        positions_opened=len(settled),
        contracts_total=contracts,
        gross_notional=round(gross, 4),
        pnl_total=round(pnl, 4),
        pnl_per_contract=round(pnl / contracts, 4) if contracts else 0.0,
        wins=wins,
        losses=losses,
        avg_edge_captured=round(avg_edge, 4),
        positions=[
            {
                "position_id": p.position_id,
                "strike": p.strike_ticker,
                "floor_strike": p.floor_strike,
                "side": p.side,
                "contracts": p.contracts,
                "fill_price": p.fill_price,
                "edge": p.edge_at_entry,
                "p_model": p.p_model_at_entry,
                "yes_payoff": p.settled_yes_payoff,
                "pnl": p.pnl,
            }
            for p in settled
        ],
    )


# ---------------------------------------------------------------------------

async def run_portfolio_backtest(
    cfg: SPBracketConfig,
    *,
    events_limit: int = 30,
    cache_dir: str | Path = "data/historical_cache",
    use_cache: bool = True,
    include_bracket_comparison: bool = True,
) -> tuple[list[PortfolioEventResult], PortfolioBacktestSummary, list[ComparisonRow]]:
    # Force-enable portfolio for the backtest config copy.
    cfg.portfolio_enabled = True

    cache_path = Path(cache_dir) / cfg.lane
    cache_path.mkdir(parents=True, exist_ok=True)
    client = KalshiHistoricalClient(cfg.kalshi_base_url)

    # Lazy import for Yahoo fetch (httpx).
    from src.sp500_bracket.backtest import fetch_bars, compute_realized_vol_per_sec

    try:
        events_meta = await client.list_settled_events(cfg.series_ticker, limit=events_limit)
        spx_bars = await fetch_bars(cfg.spx_symbol, days=5)
        if not spx_bars:
            return [], _empty_summary(cfg), []
        per_sec_vol = compute_realized_vol_per_sec(spx_bars)
        logger.info(f"[portfolio_bt:{cfg.lane}] {len(events_meta)} events, vol/sec={per_sec_vol:.6e}")

        results: list[PortfolioEventResult] = []
        comparison: list[ComparisonRow] = []
        for i, ev in enumerate(events_meta):
            ev_ticker = ev.get("event_ticker") or ""
            cache_file = cache_path / f"{ev_ticker}.json"
            try:
                if use_cache and cache_file.exists():
                    history = load_event_history(cache_file)
                else:
                    if i > 0:
                        await asyncio.sleep(1.0)
                    history = await client.snapshot_event(
                        ev_ticker, cfg.series_ticker, window_minutes=cfg.window_minutes,
                    )
                    if history.strikes:
                        save_event_history(history, cache_path)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[portfolio_bt:{cfg.lane}] skip {ev_ticker}: {e!r}")
                continue
            if not history.strikes or history.close_epoch <= 0:
                continue
            if history.close_epoch < spx_bars[0].epoch or history.open_epoch > spx_bars[-1].epoch:
                continue

            pres = replay_portfolio_event(history, spx_bars, cfg, per_second_vol=per_sec_vol)
            results.append(pres)

            if include_bracket_comparison:
                bres = bracket_replay_event(history, spx_bars, cfg, per_second_vol=per_sec_vol)
                comparison.append(ComparisonRow(
                    event_ticker=ev_ticker,
                    bracket_signals=bres.signals_fired,
                    bracket_pnl=bres.total_pnl,
                    portfolio_positions=pres.positions_opened,
                    portfolio_pnl=pres.pnl_total,
                    portfolio_gross=pres.gross_notional,
                ))

        return results, _summarise(results, cfg), comparison
    finally:
        await client.close()


def _empty_summary(cfg: SPBracketConfig) -> PortfolioBacktestSummary:
    return PortfolioBacktestSummary(
        lane=cfg.lane,
        events_total=0,
        events_with_position=0,
        positions_total=0,
        contracts_total=0,
        gross_notional_total=0.0,
        pnl_total=0.0,
        pnl_per_contract_avg=0.0,
        pnl_per_event_avg=0.0,
        win_rate=0.0,
        avg_edge_captured=0.0,
        per_hour_pnl={},
    )


def _summarise(results: Sequence[PortfolioEventResult], cfg: SPBracketConfig) -> PortfolioBacktestSummary:
    if not results:
        return _empty_summary(cfg)
    positions = sum(r.positions_opened for r in results)
    contracts = sum(r.contracts_total for r in results)
    gross = sum(r.gross_notional for r in results)
    pnl = sum(r.pnl_total for r in results)
    events_with_pos = sum(1 for r in results if r.positions_opened > 0)
    wins = sum(r.wins for r in results)
    losses = sum(r.losses for r in results)
    edges = [r.avg_edge_captured for r in results if r.positions_opened > 0]

    per_hour_pnl: dict[str, list[float]] = {}
    for r in results:
        if r.positions_opened == 0:
            continue
        dt = datetime.fromtimestamp(r.close_epoch, tz=_NY)
        key = f"{dt.hour:02d}:00"
        per_hour_pnl.setdefault(key, []).append(r.pnl_total)
    per_hour_avg = {k: round(sum(v) / len(v), 4) for k, v in per_hour_pnl.items()}

    return PortfolioBacktestSummary(
        lane=cfg.lane,
        events_total=len(results),
        events_with_position=events_with_pos,
        positions_total=positions,
        contracts_total=contracts,
        gross_notional_total=round(gross, 4),
        pnl_total=round(pnl, 4),
        pnl_per_contract_avg=round(pnl / contracts, 4) if contracts else 0.0,
        pnl_per_event_avg=round(pnl / events_with_pos, 4) if events_with_pos else 0.0,
        win_rate=round(wins / max(wins + losses, 1), 3),
        avg_edge_captured=round(statistics.mean(edges), 4) if edges else 0.0,
        per_hour_pnl=per_hour_avg,
    )
