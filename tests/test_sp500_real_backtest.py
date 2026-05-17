"""Offline tests for historical fetcher / real-backtest replay / recorder sink.

Network calls are not exercised here — we synthesise EventHistory + Bar
sequences and verify the replay engine drives the live evaluator and
executor correctly.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from src.sp500_bracket.config import SPBracketConfig
from src.sp500_bracket.types import Bar
from src.sp500_bracket.executor import Phase
from src.sp500_bracket.historical_fetcher import (
    Candle,
    EventHistory,
    StrikeHistory,
    load_event_history,
    save_event_history,
)
from src.sp500_bracket.real_backtest import (
    _build_strikes_for_minute,
    _spx_close_for_event,
    _strike_from_candle,
    replay_event,
)
from src.sp500_bracket.recorder import JSONLSink


_NY = ZoneInfo("America/New_York")


def _candle(end_ts: int, yb: float, ya: float, vol: float = 0.0) -> Candle:
    c = Candle(
        end_ts=end_ts,
        yes_bid_open=yb, yes_bid_close=yb, yes_bid_high=yb, yes_bid_low=yb,
        yes_ask_open=ya, yes_ask_close=ya, yes_ask_high=ya, yes_ask_low=ya,
        volume=vol,
    )
    c.has_quote = ya > 0 or yb > 0
    c.has_trade = vol > 0
    return c


# ============================================================
# Candle → Strike conversion
# ============================================================

def test_strike_from_candle_synthesises_no_side():
    c = _candle(end_ts=1_000_000, yb=0.55, ya=0.58)
    s = _strike_from_candle("TEST-T1", 7400.0, c)
    assert s.yes_bid == pytest.approx(0.55)
    assert s.yes_ask == pytest.approx(0.58)
    # NO_ask = 1 - YES_bid = 0.45
    assert s.no_ask == pytest.approx(0.45, abs=1e-9)
    # NO_bid = 1 - YES_ask = 0.42
    assert s.no_bid == pytest.approx(0.42, abs=1e-9)


def test_strike_from_candle_handles_one_sided_quote():
    c = _candle(end_ts=1_000_000, yb=0.0, ya=0.58)
    s = _strike_from_candle("TEST-T1", 7400.0, c)
    # YES_bid missing → NO_ask undefined (we return 0).
    assert s.no_ask == 0.0


# ============================================================
# Minute-bucketed strike snapshot
# ============================================================

def test_build_strikes_for_minute_returns_only_quoted():
    history = EventHistory(event_ticker="EV", series_ticker="SERIES",
                           open_epoch=1000, close_epoch=4600)
    sh1 = StrikeHistory(ticker="A", floor_strike=7400)
    sh1.candles[1060] = _candle(1060, 0.50, 0.52)
    sh1.candles[1120] = _candle(1120, 0, 0)  # unquoted
    history.strikes["A"] = sh1
    sh2 = StrikeHistory(ticker="B", floor_strike=7425)
    sh2.candles[1060] = _candle(1060, 0.30, 0.32)
    history.strikes["B"] = sh2

    out = _build_strikes_for_minute(history, 1060)
    tickers = {s.ticker for s in out}
    assert tickers == {"A", "B"}

    out2 = _build_strikes_for_minute(history, 1120)
    assert {s.ticker for s in out2} == set()  # A unquoted, B no data


# ============================================================
# SPX close at event close
# ============================================================

def test_spx_close_returns_last_bar_at_or_before_close():
    bars = [Bar(epoch=i * 60, close=7400.0 + i) for i in range(10)]
    # close at 60*5 = 300 → last close at or before is bars[5].close = 7405
    assert _spx_close_for_event(bars, close_epoch=300) == 7405.0
    # close way past last bar → returns last bar.
    assert _spx_close_for_event(bars, close_epoch=10_000) == bars[-1].close


# ============================================================
# Event history JSON roundtrip
# ============================================================

def test_event_history_save_and_load_roundtrip(tmp_path):
    history = EventHistory(
        event_ticker="KXINXU-26MAY15H1600",
        series_ticker="KXINXU",
        open_epoch=100,
        close_epoch=3700,
        spx_close_print=7420.5,
    )
    sh = StrikeHistory(ticker="A", floor_strike=7400.0, result="yes")
    sh.candles[160] = _candle(160, 0.50, 0.52, vol=10)
    sh.candles[220] = _candle(220, 0.55, 0.57, vol=20)
    history.strikes["A"] = sh

    out_path = save_event_history(history, tmp_path)
    assert out_path.exists()
    loaded = load_event_history(out_path)
    assert loaded.event_ticker == history.event_ticker
    assert loaded.spx_close_print == pytest.approx(7420.5)
    assert "A" in loaded.strikes
    assert loaded.strikes["A"].candles[160].yes_ask_close == 0.52
    assert loaded.strikes["A"].candles[220].volume == 20.0


# ============================================================
# Replay engine — end-to-end on a synthetic uptrend
# ============================================================

def _build_uptrend_event(open_epoch: int, close_epoch: int, *, base_spx: float = 7400.0):
    """Construct a synthetic event where SPX trends up and lands above strike 7400."""
    history = EventHistory(
        event_ticker="SYN-UPTREND",
        series_ticker="SYN",
        open_epoch=open_epoch,
        close_epoch=close_epoch,
    )
    # Two strikes: 7375 and 7400.
    # Plant candles every minute. Phase 1 entry strike will be 7400 (ATM as SPX rises through it).
    for sh_floor, ya_start, yb_start in [(7375.0, 0.20, 0.18), (7400.0, 0.55, 0.53)]:
        sh = StrikeHistory(ticker=f"SYN-T{sh_floor}", floor_strike=sh_floor)
        for i, ts in enumerate(range(open_epoch + 60, close_epoch + 1, 60)):
            # Rising YES bid/ask as SPX climbs.
            ya = min(0.95, ya_start + i * 0.02)
            yb = min(0.94, yb_start + i * 0.02)
            sh.candles[ts] = _candle(ts, yb, ya, vol=1.0)
        history.strikes[sh.ticker] = sh

    # SPX 1-min bars: linear uptrend from base_spx → base_spx + 50
    bars = []
    step = 0
    for ts in range(open_epoch, close_epoch + 1, 60):
        bars.append(Bar(epoch=ts, close=base_spx + step))
        step += 1
    return history, bars


def test_replay_event_fires_signal_and_settles_winning_yes_leg():
    open_epoch = 1_700_000_000
    close_epoch = open_epoch + 60 * 60
    history, bars = _build_uptrend_event(open_epoch, close_epoch, base_spx=7400.0)

    # Use loose-gate config so the synthetic uptrend will fire a signal.
    # Note: max_bracket_cost is raised above 1.0 because the replay synthesises
    # NO quotes from YES bid/ask (NO_ask = 1 - YES_bid). At a single instant
    # YES_ask + NO_ask = 1 + spread > 1 by construction, so the bracket-cost
    # gate would always reject a same-minute pair. In live trading the legs
    # diverge across time, which is what Phase 2 captures — but candlesticks
    # collapse intra-minute microstructure. See real_backtest.py docstring.
    cfg = SPBracketConfig(
        min_asset_move_pct=0.0001,
        lag_threshold=0.0,
        persistence_polls=1,
        kalshi_fee_cap_per_contract=0.0,
        max_bracket_cost=1.10,           # see note above
        trend_filter_enabled=False,
        chop_filter_enabled=False,
        news_blackouts_enabled=False,
        seasonality_enabled=False,
        hard_exit_enabled=False,
        time_stop_enabled=False,
        contracts_per_bracket=1,
        bracket_log="/tmp/replay_test.jsonl",
    )
    result = replay_event(history, bars, cfg, per_second_vol=1e-6)
    assert result.signals_fired >= 1
    assert result.settled >= 1
    # SPX ended above strike → at least one bracket should record YES payoff=1.
    assert any(p["settled_yes_payoff"] == 1.0 for p in result.positions)


def test_replay_event_returns_no_signals_when_ladder_unquoted():
    open_epoch = 1_700_000_000
    close_epoch = open_epoch + 60 * 60
    history = EventHistory(event_ticker="SYN-FLAT", series_ticker="SYN",
                           open_epoch=open_epoch, close_epoch=close_epoch)
    # Strikes exist but no quotes anywhere.
    sh = StrikeHistory(ticker="EMPTY-T7400", floor_strike=7400.0)
    history.strikes["EMPTY-T7400"] = sh
    bars = [Bar(epoch=ts, close=7400.0) for ts in range(open_epoch, close_epoch + 1, 60)]
    cfg = SPBracketConfig(bracket_log="/tmp/replay_empty.jsonl")
    result = replay_event(history, bars, cfg)
    assert result.signals_fired == 0


# ============================================================
# Recorder sink
# ============================================================

def test_jsonl_sink_writes_and_rotates_daily(tmp_path):
    sink = JSONLSink(tmp_path, lane="sp500")
    sink.write({"kind": "test", "n": 1})
    sink.write({"kind": "test", "n": 2})
    sink.close()
    # Find written file.
    files = list(tmp_path.glob("sp500_*.jsonl"))
    assert len(files) == 1
    lines = files[0].read_text().splitlines()
    assert len(lines) == 2
    parsed = [json.loads(l) for l in lines]
    assert parsed[0]["n"] == 1
    assert parsed[1]["n"] == 2


def test_jsonl_sink_per_lane_segregated(tmp_path):
    s1 = JSONLSink(tmp_path, lane="sp500")
    s2 = JSONLSink(tmp_path, lane="ndx")
    s1.write({"x": 1})
    s2.write({"x": 2})
    s1.close()
    s2.close()
    files = sorted(p.name for p in tmp_path.glob("*.jsonl"))
    assert any(f.startswith("sp500_") for f in files)
    assert any(f.startswith("ndx_") for f in files)
