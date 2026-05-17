"""News / economic-event blackout calendar.

Skip signal firing within ±N minutes of high-impact macro releases.
SPX/NDX show 3-10x normal vol around FOMC/CPI/NFP — GBM model misfires and
spreads widen dramatically, making bracket fills unfavourable.

Known events are date+time pairs (ET). Extend this list as needed for the
months ahead. After each release the bot resumes after `cooldown_minutes`.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

_NY = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class MacroEvent:
    name: str
    et_iso: str             # ET local time, e.g. "2026-05-21T14:00"
    pre_blackout_min: int = 15
    post_blackout_min: int = 30


# --- Hardcoded high-impact events (extend as new dates publish) ---
# Sources: FOMC schedule (federalreserve.gov), BLS CPI/NFP schedule (bls.gov).
# All times are US Eastern.
_EVENTS: tuple[MacroEvent, ...] = (
    # ---- FOMC 2026 (rate decisions, 14:00 ET; SEP + presser on quarterly) ----
    MacroEvent("FOMC", "2026-06-17T14:00", pre_blackout_min=30, post_blackout_min=90),
    MacroEvent("FOMC", "2026-07-29T14:00", pre_blackout_min=30, post_blackout_min=90),
    MacroEvent("FOMC", "2026-09-16T14:00", pre_blackout_min=30, post_blackout_min=90),
    MacroEvent("FOMC", "2026-10-28T14:00", pre_blackout_min=30, post_blackout_min=90),
    MacroEvent("FOMC", "2026-12-09T14:00", pre_blackout_min=30, post_blackout_min=90),

    # ---- CPI 2026 (typically 08:30 ET, ~2nd Wednesday) ----
    MacroEvent("CPI", "2026-06-10T08:30"),
    MacroEvent("CPI", "2026-07-15T08:30"),
    MacroEvent("CPI", "2026-08-12T08:30"),
    MacroEvent("CPI", "2026-09-10T08:30"),
    MacroEvent("CPI", "2026-10-14T08:30"),
    MacroEvent("CPI", "2026-11-12T08:30"),
    MacroEvent("CPI", "2026-12-10T08:30"),

    # ---- Nonfarm Payrolls 2026 (08:30 ET, 1st Friday) ----
    MacroEvent("NFP", "2026-06-05T08:30"),
    MacroEvent("NFP", "2026-07-02T08:30"),
    MacroEvent("NFP", "2026-08-07T08:30"),
    MacroEvent("NFP", "2026-09-04T08:30"),
    MacroEvent("NFP", "2026-10-02T08:30"),
    MacroEvent("NFP", "2026-11-06T08:30"),
    MacroEvent("NFP", "2026-12-04T08:30"),

    # ---- PPI 2026 (08:30 ET, day after CPI typically) ----
    MacroEvent("PPI", "2026-06-11T08:30"),
    MacroEvent("PPI", "2026-07-16T08:30"),
    MacroEvent("PPI", "2026-08-13T08:30"),
    MacroEvent("PPI", "2026-09-11T08:30"),
    MacroEvent("PPI", "2026-10-15T08:30"),
    MacroEvent("PPI", "2026-11-13T08:30"),
    MacroEvent("PPI", "2026-12-11T08:30"),
)


def _to_epoch(et_iso: str) -> float:
    return datetime.fromisoformat(et_iso).replace(tzinfo=_NY).timestamp()


def in_blackout(now_epoch: float, events: tuple[MacroEvent, ...] = _EVENTS) -> MacroEvent | None:
    """Return the matching MacroEvent if now_epoch is inside any blackout window."""
    for ev in events:
        try:
            ts = _to_epoch(ev.et_iso)
        except ValueError:
            continue
        if ts - ev.pre_blackout_min * 60 <= now_epoch <= ts + ev.post_blackout_min * 60:
            return ev
    return None


def upcoming_blackouts(now_epoch: float, horizon_hours: float = 24.0) -> list[MacroEvent]:
    horizon_end = now_epoch + horizon_hours * 3600.0
    out: list[MacroEvent] = []
    for ev in _EVENTS:
        try:
            ts = _to_epoch(ev.et_iso)
        except ValueError:
            continue
        if now_epoch <= ts <= horizon_end:
            out.append(ev)
    out.sort(key=lambda e: _to_epoch(e.et_iso))
    return out
