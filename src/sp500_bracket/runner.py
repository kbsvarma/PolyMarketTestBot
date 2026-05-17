"""Async runner — wires upstream feed, vol estimator, signal, executor.

One runner instance = one lane (sp500 or ndx). The multi-lane orchestrator
in `lanes.py` instantiates one runner per lane and runs them concurrently.
"""
from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging
    logger = logging.getLogger(__name__)

from src.sp500_bracket.config import SPBracketConfig
from src.sp500_bracket.executor import PaperBracketExecutor, Phase
from src.sp500_bracket.feed import UpstreamFeed
from src.sp500_bracket.ladder_arb import LadderArbDetector
from src.sp500_bracket.market_discovery import KalshiMarketClient
from src.sp500_bracket.types import HourlyEvent, pick_atm_strike
from src.sp500_bracket.signal import SPSignalEvaluator
from src.sp500_bracket.vol_estimator import RealizedVolEstimator


class SPBracketRunner:
    def __init__(self, cfg: SPBracketConfig | None = None):
        self.cfg = cfg or SPBracketConfig()
        self.feed = UpstreamFeed(
            cash_symbol=self.cfg.spx_symbol,
            futures_symbol=self.cfg.futures_symbol,
            poll_interval=self.cfg.feed_poll_seconds,
            futures_to_cash_ratio=self.cfg.futures_to_cash_ratio,
        )
        self.kalshi = KalshiMarketClient(self.cfg.kalshi_base_url, self.cfg.series_ticker)
        self.evaluator = SPSignalEvaluator(self.cfg)
        self.executor = PaperBracketExecutor(self.cfg)
        self.ladder_arb = LadderArbDetector(self.cfg)
        self.vol_estimator = (
            RealizedVolEstimator(
                symbol=self.cfg.spx_symbol,
                window_minutes=self.cfg.realized_vol_window_minutes,
                floor_annual=self.cfg.realized_vol_floor,
                ceiling_annual=self.cfg.realized_vol_ceiling,
            ) if self.cfg.realized_vol_enabled else None
        )
        self._current_event: HourlyEvent | None = None
        self._last_minute_logged: int = 0
        self._stop = asyncio.Event()
        for p in (self.cfg.signal_event_log, self.cfg.evaluation_log,
                  self.cfg.bracket_log, self.cfg.daily_summary_path,
                  self.cfg.ladder_arb_log):
            Path(p).parent.mkdir(parents=True, exist_ok=True)

    async def close(self) -> None:
        self._stop.set()
        await self.feed.close()
        await self.kalshi.close()
        if self.vol_estimator:
            await self.vol_estimator.close()

    async def run(self) -> None:
        feed_task = asyncio.create_task(self.feed.run_loop(self._stop))
        try:
            await self.feed.fetch_once()
            if self.vol_estimator:
                ok = await self.vol_estimator.warmup(days=5)
                if ok:
                    snap = self.vol_estimator.snapshot()
                    self.evaluator.update_per_second_vol(snap.per_second_vol)
                    logger.info(
                        f"[runner:{self.cfg.lane}] vol warmup annual={snap.annual_vol_pct:.3f} "
                        f"samples={snap.sample_count}"
                    )
            while not self._stop.is_set():
                try:
                    await self._tick()
                except Exception as e:  # noqa: BLE001
                    logger.exception(f"[runner:{self.cfg.lane}] tick error: {e!r}")
                await asyncio.sleep(2.0)
        finally:
            self._stop.set()
            await feed_task

    async def _tick(self) -> None:
        if not self.feed.is_fresh(self.cfg.feed_max_staleness_seconds):
            return
        tick = self.feed.last_tick()
        if tick is None:
            return
        spx = tick.last
        now = time.time()

        # Refresh realised vol every full minute.
        if self.vol_estimator and tick.market_time > 0:
            minute = tick.market_time // 60
            if minute != self._last_minute_logged:
                self.vol_estimator.push_minute_close(tick.market_time, tick.cash_last or spx)
                self._last_minute_logged = minute
                snap = self.vol_estimator.snapshot()
                self.evaluator.update_per_second_vol(snap.per_second_vol)

        if self._current_event is None or now >= self._current_event.close_time_epoch:
            await self._roll_event(spx, now)
            if self._current_event is None:
                return

        strikes = await self.kalshi.fetch_strikes(self._current_event.event_ticker)
        if not strikes:
            return

        # Ladder arb check (independent of bracket signal).
        arbs = self.ladder_arb.scan(strikes)
        for a in arbs:
            self.ladder_arb.log(a, self._current_event.event_ticker, spx)

        atm = pick_atm_strike(strikes, spx)
        if atm is None:
            return

        self.executor.on_market_update(atm, now, spx_now=spx)

        if self.executor.has_open_bracket_for_strike(atm.ticker):
            return

        signal = self.evaluator.evaluate(spx, atm, now)
        self._log_eval({
            "ts": now,
            "lane": self.cfg.lane,
            "spx": spx,
            "spx_source": tick.source,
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
            "per_second_vol": signal.per_second_vol,
            "seasonality_mult": signal.seasonality_mult,
            "chop_score": signal.chop_score,
            "ema_slope_sign": signal.ema_slope_sign,
            "blackout": signal.blackout_event,
        })

        if signal.fired:
            self._log_signal_event(signal, atm)
            self.executor.on_signal(signal)

    async def _roll_event(self, spx: float, now: float) -> None:
        prior = self._current_event
        events = await self.kalshi.fetch_open_events()
        active = next((e for e in events if e.close_time_epoch > now), None)

        if prior is not None and (active is None or active.event_ticker != prior.event_ticker):
            settled = self.executor.on_window_close(spx, now)
            if settled:
                logger.info(f"[runner:{self.cfg.lane}] settled {len(settled)} brackets at SPX={spx:.2f}")
            self._write_daily_summary()

        self._current_event = active
        if active is not None:
            window_open = active.close_time_epoch - self.cfg.window_minutes * 60
            self.evaluator.on_window_open(window_open, active.close_time_epoch, spx)
            logger.info(
                f"[runner:{self.cfg.lane}] rolled event={active.event_ticker} "
                f"close={datetime.fromtimestamp(active.close_time_epoch, tz=timezone.utc).isoformat()} "
                f"spx={spx:.2f}"
            )

    # ---- logging ----

    def _log_eval(self, record: dict) -> None:
        with open(self.cfg.evaluation_log, "a") as f:
            f.write(json.dumps(record) + "\n")

    def _log_signal_event(self, signal, strike) -> None:
        rec = {
            "ts": signal.fired_at_epoch,
            "lane": self.cfg.lane,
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
            "per_second_vol": signal.per_second_vol,
            "seasonality_mult": signal.seasonality_mult,
            "chop_score": signal.chop_score,
            "ema_slope_sign": signal.ema_slope_sign,
        }
        with open(self.cfg.signal_event_log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"[signal:{self.cfg.lane}] FIRED {signal.side} on {strike.ticker} @ {signal.yes_ask:.2f}/{signal.no_ask:.2f}")

    def _write_daily_summary(self) -> None:
        positions = self.executor.positions()
        settled = [p for p in positions if p.phase == Phase.SETTLED]
        if not settled:
            return
        total_pnl = sum(p.pnl for p in settled)
        wins = sum(1 for p in settled if p.pnl > 0)
        summary = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "lane": self.cfg.lane,
            "settled_brackets": len(settled),
            "wins": wins,
            "losses": len(settled) - wins,
            "win_rate": round(wins / len(settled), 3) if settled else 0.0,
            "total_pnl": round(total_pnl, 4),
            "avg_pnl_per_bracket": round(total_pnl / len(settled), 4) if settled else 0.0,
        }
        with open(self.cfg.daily_summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"[summary:{self.cfg.lane}] {summary}")
