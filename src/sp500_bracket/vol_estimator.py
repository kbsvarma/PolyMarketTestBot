"""Rolling realized volatility estimator from 1-min bars.

Replaces the static `spx_annual_vol_pct=0.16` default with an adaptive
per-second vol that reflects today's regime. Annualized realized vol on
SPX/NDX can vary 10%-40% across regimes — a static value is a known
calibration miss.

Volatility is computed from log returns of 1-min closes, then scaled to
per-second units for the GBM lag-gap model.
"""
from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass
from typing import Any

import httpx

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging
    logger = logging.getLogger(__name__)


# Seconds per RTH trading year: 252 days * 6.5 hours * 60 min * 60 sec.
_SEC_PER_RTH_YEAR = 252.0 * 6.5 * 3600.0
# Minutes per RTH trading year (for converting from 1-min returns).
_MIN_PER_RTH_YEAR = 252.0 * 6.5 * 60.0


@dataclass
class VolSnapshot:
    annual_vol_pct: float       # annualised realised vol
    per_second_vol: float       # vol/sqrt(sec) for GBM model
    sample_count: int           # number of 1-min returns used
    floor_clamped: bool = False
    ceiling_clamped: bool = False


class RealizedVolEstimator:
    """Maintains a rolling window of 1-min returns; emits annual vol + per-sec vol.

    Warmup is done from Yahoo's chart endpoint (5-day, 1-min). After warmup the
    caller pushes new 1-min closes incrementally to keep the window fresh.
    """

    def __init__(
        self,
        symbol: str,
        window_minutes: int = 390,        # ~1 RTH day of 1-min bars
        floor_annual: float = 0.06,       # never go below 6% annualised
        ceiling_annual: float = 0.80,     # never go above 80% (regime guard)
    ):
        self.symbol = symbol
        self.window_minutes = window_minutes
        self.floor_annual = floor_annual
        self.ceiling_annual = ceiling_annual
        self._closes: deque[tuple[int, float]] = deque(maxlen=window_minutes + 1)
        self._http = httpx.AsyncClient(timeout=15.0, headers={"User-Agent": "SPBracketBot/1.0"})

    async def close(self) -> None:
        await self._http.aclose()

    async def warmup(self, days: int = 5) -> bool:
        """Backfill the rolling window from Yahoo's 1-min chart endpoint."""
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{self.symbol}"
        try:
            r = await self._http.get(url, params={"interval": "1m", "range": f"{days}d"})
            r.raise_for_status()
            payload = r.json()
            result = (payload.get("chart") or {}).get("result") or []
            if not result:
                return False
            ts = result[0].get("timestamp") or []
            closes = ((result[0].get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
            count = 0
            for t, c in zip(ts, closes):
                if c is None or c <= 0:
                    continue
                self._closes.append((int(t), float(c)))
                count += 1
            logger.info(f"[vol] warmup symbol={self.symbol} bars={count}")
            return count > 30
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[vol] warmup failed for {self.symbol}: {e!r}")
            return False

    def push_minute_close(self, ts: int, close: float) -> None:
        if close <= 0:
            return
        if self._closes and self._closes[-1][0] == ts:
            self._closes[-1] = (ts, close)
            return
        self._closes.append((ts, close))

    def snapshot(self) -> VolSnapshot:
        closes = [c for _, c in self._closes]
        if len(closes) < 5:
            v = self.floor_annual
            return VolSnapshot(v, v / math.sqrt(_SEC_PER_RTH_YEAR), len(closes), floor_clamped=True)
        rets: list[float] = []
        for i in range(1, len(closes)):
            prev, curr = closes[i - 1], closes[i]
            if prev > 0 and curr > 0:
                rets.append(math.log(curr / prev))
        if len(rets) < 5:
            v = self.floor_annual
            return VolSnapshot(v, v / math.sqrt(_SEC_PER_RTH_YEAR), len(rets), floor_clamped=True)
        sd_per_min = statistics.pstdev(rets)
        annual = sd_per_min * math.sqrt(_MIN_PER_RTH_YEAR)
        floor = annual < self.floor_annual
        ceil = annual > self.ceiling_annual
        if floor:
            annual = self.floor_annual
        elif ceil:
            annual = self.ceiling_annual
        per_sec = annual / math.sqrt(_SEC_PER_RTH_YEAR)
        return VolSnapshot(annual, per_sec, len(rets), floor_clamped=floor, ceiling_clamped=ceil)
