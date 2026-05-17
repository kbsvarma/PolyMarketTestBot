"""EMA slope + chop filter for the S&P bracket signal.

Two independent gates:
  1. ChopFilter — at :00-second checkpoints sampled every N seconds (e.g. 30s),
     require monotonic movement in the signal direction for the last K samples.
     Filters out whipsaw oscillation that pollutes lag-gap signals.
  2. EMATrendFilter — short EMA slope must agree with the entry direction.
     Smooths noise from individual ticks.

Both are stateful and reset on window open.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass


@dataclass
class _Checkpoint:
    epoch: int
    price: float


class ChopFilter:
    """Records prices at quantised time grid; checks directional monotonicity.

    `sample_interval_sec` — quantise time so we don't double-record a sample.
    `lookback_samples` — how many recent samples must agree in direction.
    """

    def __init__(self, sample_interval_sec: int = 30, lookback_samples: int = 4):
        self.sample_interval_sec = sample_interval_sec
        self.lookback_samples = lookback_samples
        self._samples: deque[_Checkpoint] = deque(maxlen=lookback_samples * 4)
        self._last_quant: int = -1

    def reset(self) -> None:
        self._samples.clear()
        self._last_quant = -1

    def record(self, price: float, now_epoch: float | None = None) -> None:
        ts = int(now_epoch if now_epoch is not None else time.time())
        quant = ts - (ts % self.sample_interval_sec)
        if quant == self._last_quant:
            return
        self._last_quant = quant
        self._samples.append(_Checkpoint(epoch=quant, price=price))

    def is_directional(self, direction: int) -> bool:
        """`direction` = +1 for up, -1 for down. Returns True if last
        `lookback_samples` show net move in that direction AND most steps
        also move in that direction (allows 1 chop tolerance)."""
        if len(self._samples) < self.lookback_samples:
            return False
        recent = list(self._samples)[-self.lookback_samples:]
        net = recent[-1].price - recent[0].price
        if direction > 0 and net <= 0:
            return False
        if direction < 0 and net >= 0:
            return False
        good = bad = 0
        for i in range(1, len(recent)):
            step = recent[i].price - recent[i - 1].price
            if (step > 0 and direction > 0) or (step < 0 and direction < 0):
                good += 1
            elif (step > 0 and direction < 0) or (step < 0 and direction > 0):
                bad += 1
        steps = good + bad
        if steps == 0:
            return False
        # Reject oscillation. Tolerate one against step only if we have ≥4 steps.
        max_bad = 1 if steps >= 4 else 0
        return bad <= max_bad and good >= steps - max_bad

    def directional_score(self) -> float:
        """Fraction of recent steps moving in the dominant direction."""
        if len(self._samples) < 2:
            return 0.0
        recent = list(self._samples)
        ups = downs = 0
        for i in range(1, len(recent)):
            d = recent[i].price - recent[i - 1].price
            if d > 0:
                ups += 1
            elif d < 0:
                downs += 1
        total = ups + downs
        return 0.0 if total == 0 else max(ups, downs) / total


class EMATrendFilter:
    """Exponential moving average over recent ticks.

    Returns slope sign comparing current EMA to its value `lag_seconds` ago.
    """

    def __init__(self, alpha: float = 0.05, lag_seconds: float = 60.0):
        self.alpha = alpha
        self.lag_seconds = lag_seconds
        self._ema: float | None = None
        self._history: deque[tuple[float, float]] = deque(maxlen=2000)

    def reset(self) -> None:
        self._ema = None
        self._history.clear()

    def update(self, price: float, now_epoch: float | None = None) -> None:
        ts = now_epoch if now_epoch is not None else time.time()
        if self._ema is None:
            self._ema = price
        else:
            self._ema = self.alpha * price + (1.0 - self.alpha) * self._ema
        self._history.append((ts, self._ema))

    def slope_sign(self, now_epoch: float | None = None) -> int:
        """Returns +1, -1, or 0 for the slope of EMA over the last `lag_seconds`."""
        if not self._history:
            return 0
        ts_now = now_epoch if now_epoch is not None else self._history[-1][0]
        threshold_ts = ts_now - self.lag_seconds
        past = next((p for t, p in self._history if t >= threshold_ts), None)
        if past is None:
            past = self._history[0][1]
        delta = self._history[-1][1] - past
        # Require move of at least 0.005% of current EMA to count as a real slope.
        eps = abs(self._history[-1][1]) * 5e-5
        if abs(delta) < eps:
            return 0
        return 1 if delta > 0 else -1
