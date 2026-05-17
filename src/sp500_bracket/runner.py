"""Async runner that wires feed + Kalshi discovery + signal + paper executor."""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging
    logger = logging.getLogger(__name__)

from src.sp500_bracket.config import SPBracketConfig
from src.sp500_bracket.feed import SPXFeed
from src.sp500_bracket.market_discovery import (
    HourlyEvent,
    KalshiMarketClient,
    pick_atm_strike,
)
from src.sp500_bracket.signal import SPSignalEvaluator


class SPBracketRunner:
    def __init__(self, cfg: SPBracketConfig | None = None):
        self.cfg = cfg or SPBracketConfig()
        self.feed = SPXFeed(symbol=self.cfg.spx_symbol, poll_interval=self.cfg.feed_poll_seconds)
        self.kalshi = KalshiMarketClient(self.cfg.kalshi_base_url, self.cfg.series_ticker)
        self.evaluator = SPSignalEvaluator(self.cfg)
        from src.sp500_bracket.executor import PaperBracketExecutor
        self.executor = PaperBracketExecutor(self.cfg)
        self._current_event: HourlyEvent | None = None
        self._stop = asyncio.Event()
        Path(self.cfg.signal_event_log).parent.mkdir(parents=True, exist_ok=True)
        Path(self.cfg.evaluation_log).parent.mkdir(parents=True, exist_ok=True)
        Path(self.cfg.daily_summary_path).parent.mkdir(parents=True, exist_ok=True)

    async def close(self) -> None:
        self._stop.set()
        await self.feed.close()
        await self.kalshi.close()

    async def run(self) -> None:
        # Kick off background feed loop.
        feed_task = asyncio.create_task(self.feed.run_loop(self._stop))
        try:
            # Prime the feed once before we start trading.
            await self.feed.fetch_once()
            while not self._stop.is_set():
                try:
                    await self._tick()
                except Exception as e:  # noqa: BLE001
                    logger.exception(f"[runner] tick error: {e!r}")
                await asyncio.sleep(2.0)
        finally:
            self._stop.set()
            await feed_task

    async def _tick(self) -> None:
        # 1. Make sure we have a fresh SPX print.
        if not self.feed.is_fresh(self.cfg.feed_max_staleness_seconds):
            return
        tick = self.feed.last_tick()
        if tick is None:
            return
        spx = tick.last
        now = time.time()

        # 2. Ensure we have the active event + strikes for the current hour.
        if self._current_event is None or now >= self._current_event.close_time_epoch:
            await self._roll_event(spx, now)
            if self._current_event is None:
                return  # no open event right now (market closed)

        strikes = await self.kalshi.fetch_strikes(self._current_event.event_ticker)
        if not strikes:
            return
        atm = pick_atm_strike(strikes, spx)
        if atm is None:
            return

        # 3. Drive executor with latest quote (Phase 2 arming / lock).
        self.executor.on_market_update(atm, now)

        # 4. Skip new signals if we already have an open bracket on this strike.
        if self.executor.has_open_bracket_for_strike(atm.ticker):
            self._log_eval({"reason": "BRACKET_OPEN", "strike": atm.ticker})
            return

        # 5. Run signal eval.
        signal = self.evaluator.evaluate(spx, atm, now)
        self._log_eval({
            "ts": now,
            "spx": spx,
            "spx_open": signal.spx_open,
            "strike": atm.ticker,
            "floor_strike": atm.floor_strike,
            "yes_ask": atm.yes_ask,
            "no_ask": atm.no_ask,
            "fair_p_up": signal.fair_p_up,
            "lag_gap": signal.lag_gap,
            "bracket_cost": signal.bracket_cost,
            "asset_move_pct": signal.asset_move_pct,
            "minutes_remaining": signal.minutes_remaining,
            "side": signal.side,
            "reason": signal.reason,
            "fired": signal.fired,
        })

        if signal.fired:
            self._log_signal_event(signal, atm)
            self.executor.on_signal(signal)

    async def _roll_event(self, spx: float, now: float) -> None:
        """Find next open KXINXU event. Settle prior event if we just closed one."""
        prior = self._current_event
        events = await self.kalshi.fetch_open_events()
        # The next active event is the one whose close_time is in the future.
        active = next((e for e in events if e.close_time_epoch > now), None)

        # If we had an event that just closed, settle paper positions against SPX.
        if prior is not None and (active is None or active.event_ticker != prior.event_ticker):
            settled = self.executor.on_window_close(spx, now)
            if settled:
                logger.info(f"[runner] settled {len(settled)} brackets at SPX={spx:.2f}")
            self._write_daily_summary()

        self._current_event = active
        if active is not None:
            # Set window open price to current SPX (best-effort: we may have started mid-window).
            window_open = active.close_time_epoch - self.cfg.window_minutes * 60
            self.evaluator.on_window_open(window_open, active.close_time_epoch, spx)
            logger.info(
                f"[runner] rolled to event={active.event_ticker} "
                f"close={datetime.fromtimestamp(active.close_time_epoch, tz=timezone.utc).isoformat()} "
                f"spx_anchor={spx:.2f}"
            )

    # ---- logging ----

    def _log_eval(self, record: dict) -> None:
        with open(self.cfg.evaluation_log, "a") as f:
            f.write(json.dumps(record) + "\n")

    def _log_signal_event(self, signal, strike) -> None:
        rec = {
            "ts": signal.fired_at_epoch,
            "side": signal.side,
            "strike": strike.ticker,
            "floor_strike": strike.floor_strike,
            "spx": signal.spx,
            "spx_open": signal.spx_open,
            "yes_ask": signal.yes_ask,
            "no_ask": signal.no_ask,
            "fair_p_up": signal.fair_p_up,
            "lag_gap": signal.lag_gap,
            "bracket_cost": signal.bracket_cost,
            "minutes_remaining": signal.minutes_remaining,
            "asset_move_pct": signal.asset_move_pct,
        }
        with open(self.cfg.signal_event_log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"[signal] FIRED {signal.side} on {strike.ticker} @ {signal.yes_ask:.2f}/{signal.no_ask:.2f}")

    def _write_daily_summary(self) -> None:
        positions = self.executor.positions()
        from src.sp500_bracket.executor import Phase
        settled = [p for p in positions if p.phase == Phase.SETTLED]
        if not settled:
            return
        total_pnl = sum(p.pnl for p in settled)
        wins = sum(1 for p in settled if p.pnl > 0)
        summary = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "settled_brackets": len(settled),
            "wins": wins,
            "losses": len(settled) - wins,
            "win_rate": round(wins / len(settled), 3) if settled else 0.0,
            "total_pnl": round(total_pnl, 4),
            "avg_pnl_per_bracket": round(total_pnl / len(settled), 4) if settled else 0.0,
        }
        with open(self.cfg.daily_summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"[summary] {summary}")
