"""Intraday volatility seasonality multiplier.

SPX/NDX 1-min realized vol follows a well-documented U-shape during RTH:
  - 09:30-10:00 ET: very high (overnight news + opening auction unwind)
  - 10:00-12:00 ET: declining
  - 12:00-14:00 ET: lunch lull (lowest realized vol)
  - 14:00-15:30 ET: rising (positioning into close)
  - 15:30-16:00 ET: peak (closing auction, MOC imbalances)

We multiply the rolling realized-vol estimate by an hour-of-day multiplier
so the GBM model uses time-appropriate vol for the remaining window.

Multipliers are calibrated to typical SPX intraday vol profile, normalised
so the daily average is ~1.0.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo


_NY = ZoneInfo("America/New_York")


# Half-hour buckets [09:30, 10:00) ... [15:30, 16:00). Calibrated from typical
# SPX intraday vol profile (Heston & Korajczyk 1995 style; refreshed numbers).
_HALFHOUR_MULTIPLIERS: dict[tuple[int, int], float] = {
    (9, 30):  1.55,    # opening burst
    (10, 0):  1.20,
    (10, 30): 1.00,
    (11, 0):  0.90,
    (11, 30): 0.80,
    (12, 0):  0.70,
    (12, 30): 0.70,
    (13, 0):  0.75,
    (13, 30): 0.85,
    (14, 0):  0.95,
    (14, 30): 1.05,
    (15, 0):  1.25,
    (15, 30): 1.50,    # closing auction
}


def _bucket(hour: int, minute: int) -> tuple[int, int]:
    bm = 0 if minute < 30 else 30
    return (hour, bm)


def hourly_vol_multiplier(now_epoch: float) -> float:
    """Return the intraday vol multiplier for the half-hour containing `now_epoch`.

    Outside RTH returns 1.0 (overnight ES/NQ futures vol is a separate regime).
    """
    dt = datetime.fromtimestamp(now_epoch, tz=_NY)
    if dt.weekday() >= 5:
        return 1.0
    h, m = dt.hour, dt.minute
    if h < 9 or (h == 9 and m < 30) or h >= 16:
        return 1.0
    return _HALFHOUR_MULTIPLIERS.get(_bucket(h, m), 1.0)


def vol_remaining_until_window_close(
    *,
    per_second_vol: float,
    now_epoch: float,
    window_close_epoch: float,
) -> float:
    """Integrate (seasonality * per_second_vol)^2 * dt over [now, close]; return sqrt.

    Approximation: sample multiplier at midpoint of each 60-second slice.
    Returns total vol (sigma * sqrt(T_remaining_effective)) for GBM.
    """
    import math
    if window_close_epoch <= now_epoch:
        return 1e-9
    var_total = 0.0
    t = now_epoch
    while t < window_close_epoch:
        slice_end = min(t + 60.0, window_close_epoch)
        midpoint = 0.5 * (t + slice_end)
        m = hourly_vol_multiplier(midpoint)
        dt = slice_end - t
        var_total += (m * per_second_vol) ** 2 * dt
        t = slice_end
    return math.sqrt(var_total)
