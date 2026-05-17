"""Offline tests for the S&P / Nasdaq bracket strategy.

Covers signal gates, executor lifecycle (including new exits), ladder
arbitrage detector, intraday seasonality, news calendar, trend/chop
filters, and Kelly sizing.

Uses synthetic strikes + mock prices — no live API calls.
"""
from __future__ import annotations

import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from src.sp500_bracket.config import SPBracketConfig, make_nasdaq_config
from src.sp500_bracket.executor import PaperBracketExecutor, Phase
from src.sp500_bracket.ladder_arb import LadderArbDetector
from src.sp500_bracket.news_calendar import MacroEvent, in_blackout
from src.sp500_bracket.seasonality import (
    hourly_vol_multiplier,
    vol_remaining_until_window_close,
)
from src.sp500_bracket.signal import SignalEvent, SPSignalEvaluator
from src.sp500_bracket.sizing import kelly_contracts, select_size
from src.sp500_bracket.trend_filter import ChopFilter, EMATrendFilter
from src.sp500_bracket.types import Strike, pick_atm_strike

_NY = ZoneInfo("America/New_York")


def _strike(floor: float, yes_ask: float = 0.50, no_ask: float = 0.50,
            yes_size: int = 100, no_size: int = 100) -> Strike:
    return Strike(
        ticker=f"KXINXU-TEST-T{floor - 0.0001:.4f}",
        floor_strike=floor,
        yes_bid=max(0.0, yes_ask - 0.01),
        yes_ask=yes_ask,
        no_bid=max(0.0, no_ask - 0.01),
        no_ask=no_ask,
        yes_bid_size=yes_size,
        yes_ask_size=yes_size,
        no_bid_size=no_size,
        no_ask_size=no_size,
    )


# ============================================================
# Strike picker
# ============================================================

def test_pick_atm_returns_closest_quoted_strike():
    strikes = [_strike(7300, 0.10, 0.90), _strike(7325, 0.50, 0.50), _strike(7350, 0.90, 0.10)]
    assert pick_atm_strike(strikes, spx=7330).floor_strike == 7325


def test_pick_atm_skips_unquoted_strikes_when_others_exist():
    strikes = [_strike(7300, 0.0, 0.0), _strike(7325, 0.50, 0.50)]
    assert pick_atm_strike(strikes, spx=7301).floor_strike == 7325


# ============================================================
# Signal evaluator — gate stack
# ============================================================

def _cfg_open_gates(**overrides):
    """Config that opens all gates so we can isolate one gate at a time in tests."""
    defaults = dict(
        min_asset_move_pct=0.0001,
        lag_threshold=0.0,
        persistence_polls=1,
        kalshi_fee_cap_per_contract=0.0,
        trend_filter_enabled=False,
        chop_filter_enabled=False,
        news_blackouts_enabled=False,
        seasonality_enabled=False,
    )
    defaults.update(overrides)
    return SPBracketConfig(**defaults)


def test_signal_no_window_state_returns_no_fire():
    ev = SPSignalEvaluator(SPBracketConfig())
    out = ev.evaluate(spx_now=7400, strike=_strike(7400))
    assert not out.fired and out.reason == "NO_WINDOW_STATE"


def test_signal_time_gate_blocks_late_fires():
    ev = SPSignalEvaluator(_cfg_open_gates())
    now = 1_000_000
    ev.on_window_open(now - 56 * 60, now + 4 * 60, spx_open=7400)
    out = ev.evaluate(spx_now=7420, strike=_strike(7400), now_epoch=now)
    assert out.reason == "TIME_GATE_FAIL"


def test_signal_asset_move_gate_blocks_flat_market():
    cfg = _cfg_open_gates(min_asset_move_pct=0.001)  # require 0.1% move
    ev = SPSignalEvaluator(cfg)
    now = 1_000_000
    ev.on_window_open(now - 10 * 60, now + 50 * 60, spx_open=7400)
    out = ev.evaluate(spx_now=7400.5, strike=_strike(7400), now_epoch=now)
    assert out.reason == "ASSET_MOVE_INSUFFICIENT"


def test_signal_fires_when_all_gates_pass():
    ev = SPSignalEvaluator(_cfg_open_gates())
    now = 1_000_000
    ev.on_window_open(now - 10 * 60, now + 50 * 60, spx_open=7400)
    strike = _strike(7395, yes_ask=0.55, no_ask=0.40)
    out = ev.evaluate(spx_now=7410, strike=strike, now_epoch=now)
    assert out.fired, f"expected fire, got reason={out.reason}"
    assert out.side == "BUY_YES"
    assert out.fair_p_up > 0.55


def test_signal_cooldown_blocks_duplicate_same_side():
    ev = SPSignalEvaluator(_cfg_open_gates())
    now = 1_000_000
    ev.on_window_open(now - 10 * 60, now + 50 * 60, spx_open=7400)
    strike = _strike(7395, yes_ask=0.55, no_ask=0.40)
    assert ev.evaluate(spx_now=7410, strike=strike, now_epoch=now).fired
    second = ev.evaluate(spx_now=7411, strike=strike, now_epoch=now + 5)
    assert second.reason == "ALREADY_FIRED_THIS_WINDOW"


def test_signal_bracket_cost_gate_rejects_expensive_pair():
    cfg = _cfg_open_gates(max_bracket_cost=0.95, kalshi_fee_cap_per_contract=0.0)
    ev = SPSignalEvaluator(cfg)
    now = 1_000_000
    ev.on_window_open(now - 10 * 60, now + 50 * 60, spx_open=7400)
    strike = _strike(7395, yes_ask=0.55, no_ask=0.45)
    out = ev.evaluate(spx_now=7410, strike=strike, now_epoch=now)
    assert out.reason == "BRACKET_COST_TOO_HIGH"


def test_signal_news_blackout_blocks_fmcc_window():
    cfg = _cfg_open_gates(news_blackouts_enabled=True)
    # Pick a known FOMC time and ensure it blocks.
    fomc_et = datetime(2026, 6, 17, 14, 0, tzinfo=_NY).timestamp()
    ev = SPSignalEvaluator(cfg)
    ev.on_window_open(int(fomc_et - 10 * 60), int(fomc_et + 50 * 60), spx_open=7400)
    strike = _strike(7395, yes_ask=0.55, no_ask=0.40)
    out = ev.evaluate(spx_now=7410, strike=strike, now_epoch=fomc_et + 60)
    assert "BLACKOUT" in out.reason


def test_signal_ema_trend_blocks_contradicting_direction():
    cfg = _cfg_open_gates(trend_filter_enabled=True)
    ev = SPSignalEvaluator(cfg)
    now = 1_000_000
    ev.on_window_open(now - 10 * 60, now + 50 * 60, spx_open=7400)
    # Feed downtrend ticks first; then ask for a BUY_YES fire — should be blocked.
    for i in range(20):
        ev.observe_price(7400 - i * 0.5, now_epoch=now + i)
    out = ev.evaluate(spx_now=7395, strike=_strike(7395, yes_ask=0.55, no_ask=0.40), now_epoch=now + 90)
    # The bias is downward; BUY_YES would need upward slope.
    assert out.reason in ("EMA_TREND_CONTRA", "CHOP_FILTER_FAIL", "ASSET_MOVE_INSUFFICIENT", "LAG_GAP_INSUFFICIENT")


# ============================================================
# Intraday seasonality
# ============================================================

def test_seasonality_multiplier_peaks_at_open_and_close():
    open_ts = datetime(2026, 5, 19, 9, 30, tzinfo=_NY).timestamp()
    close_ts = datetime(2026, 5, 19, 15, 30, tzinfo=_NY).timestamp()
    lunch_ts = datetime(2026, 5, 19, 12, 30, tzinfo=_NY).timestamp()
    assert hourly_vol_multiplier(open_ts) > hourly_vol_multiplier(lunch_ts)
    assert hourly_vol_multiplier(close_ts) > hourly_vol_multiplier(lunch_ts)


def test_seasonality_returns_one_outside_rth():
    midnight = datetime(2026, 5, 19, 2, 0, tzinfo=_NY).timestamp()
    assert hourly_vol_multiplier(midnight) == 1.0


def test_vol_remaining_integration_monotonic_in_time():
    now = datetime(2026, 5, 19, 10, 0, tzinfo=_NY).timestamp()
    short = vol_remaining_until_window_close(per_second_vol=1e-5, now_epoch=now, window_close_epoch=now + 600)
    long = vol_remaining_until_window_close(per_second_vol=1e-5, now_epoch=now, window_close_epoch=now + 1800)
    assert long > short > 0


# ============================================================
# News calendar
# ============================================================

def test_news_blackout_returns_event_inside_window():
    fomc_et = datetime(2026, 6, 17, 14, 0, tzinfo=_NY).timestamp()
    assert in_blackout(fomc_et + 60) is not None
    assert in_blackout(fomc_et - 60) is not None


def test_news_blackout_returns_none_well_outside():
    fomc_et = datetime(2026, 6, 17, 14, 0, tzinfo=_NY).timestamp()
    assert in_blackout(fomc_et + 6 * 3600) is None


# ============================================================
# Chop filter + EMA trend
# ============================================================

def test_chop_filter_requires_directional_samples():
    cf = ChopFilter(sample_interval_sec=30, lookback_samples=4)
    # Feed 4 monotonic-up samples in different 30s buckets.
    base = 1_000_000
    for i, p in enumerate([7400, 7402, 7404, 7406]):
        cf.record(p, now_epoch=base + i * 30)
    assert cf.is_directional(+1)
    assert not cf.is_directional(-1)


def test_chop_filter_rejects_oscillating_samples():
    cf = ChopFilter(sample_interval_sec=30, lookback_samples=4)
    base = 1_000_000
    # Oscillating pattern.
    for i, p in enumerate([7400, 7405, 7400, 7405]):
        cf.record(p, now_epoch=base + i * 30)
    assert not cf.is_directional(+1)
    assert not cf.is_directional(-1)


def test_ema_trend_slope_positive_for_uptrend():
    ema = EMATrendFilter(alpha=0.3, lag_seconds=30)
    base = 1_000_000
    for i in range(60):
        ema.update(7400 + i * 0.5, now_epoch=base + i)
    assert ema.slope_sign(now_epoch=base + 60) == +1


def test_ema_trend_slope_negative_for_downtrend():
    ema = EMATrendFilter(alpha=0.3, lag_seconds=30)
    base = 1_000_000
    for i in range(60):
        ema.update(7400 - i * 0.5, now_epoch=base + i)
    assert ema.slope_sign(now_epoch=base + 60) == -1


# ============================================================
# Kelly sizing
# ============================================================

def test_kelly_returns_min_when_no_edge():
    cfg = SPBracketConfig(kelly_sizing_enabled=True, kelly_min_contracts=1, kelly_max_contracts=20)
    assert kelly_contracts(cfg=cfg, edge=0.0, win_payoff=0.3) == 1


def test_kelly_returns_more_contracts_for_higher_edge():
    cfg = SPBracketConfig(
        kelly_sizing_enabled=True,
        kelly_bankroll_usd=1000,
        kelly_fraction=0.5,
        kelly_min_contracts=1,
        kelly_max_contracts=200,
    )
    low = kelly_contracts(cfg=cfg, edge=0.02, win_payoff=0.10)
    high = kelly_contracts(cfg=cfg, edge=0.20, win_payoff=0.10)
    assert high > low


def test_kelly_caps_at_max():
    cfg = SPBracketConfig(
        kelly_sizing_enabled=True,
        kelly_bankroll_usd=1_000_000,
        kelly_fraction=1.0,
        kelly_max_contracts=10,
    )
    assert kelly_contracts(cfg=cfg, edge=0.99, win_payoff=0.01) == 10


def test_select_size_returns_static_when_kelly_disabled():
    cfg = SPBracketConfig(kelly_sizing_enabled=False, contracts_per_bracket=7)
    assert select_size(cfg, edge=0.5, win_payoff=0.5) == 7


# ============================================================
# Ladder arbitrage detector
# ============================================================

def test_ladder_arb_finds_monotonicity_violation():
    cfg = SPBracketConfig(kalshi_fee_cap_per_contract=0.0)
    det = LadderArbDetector(cfg)
    # P(>=7300) should be HIGHER than P(>=7325). If yes_ask(7300)=0.30 and
    # no_ask(7325)=0.30 → cost=0.60 → arb (pays $1 always after both legs).
    strikes = [
        _strike(7300, yes_ask=0.30, no_ask=0.70),
        _strike(7325, yes_ask=0.10, no_ask=0.30),
    ]
    arbs = det.scan(strikes)
    assert len(arbs) == 1
    assert arbs[0].kind == "MONOTONICITY"
    assert arbs[0].net_edge_per_contract > 0.3


def test_ladder_arb_returns_nothing_for_well_behaved_ladder():
    cfg = SPBracketConfig(kalshi_fee_cap_per_contract=0.0)
    det = LadderArbDetector(cfg)
    # Monotonic, well-behaved prices.
    strikes = [
        _strike(7300, yes_ask=0.80, no_ask=0.21),
        _strike(7325, yes_ask=0.50, no_ask=0.51),
        _strike(7350, yes_ask=0.20, no_ask=0.81),
    ]
    arbs = det.scan(strikes)
    assert arbs == []


def test_ladder_arb_finds_butterfly_violation():
    cfg = SPBracketConfig(kalshi_fee_cap_per_contract=0.0)
    det = LadderArbDetector(cfg)
    # Underpriced middle strike pulls butterfly negative.
    # cost = yes(a) + 2*no(b) + yes(c); to be arb, < 1.
    strikes = [
        _strike(7300, yes_ask=0.10, no_ask=0.90),
        _strike(7325, yes_ask=0.50, no_ask=0.10),   # very underpriced NO
        _strike(7350, yes_ask=0.05, no_ask=0.95),
    ]
    arbs = det.scan(strikes)
    # Cost = 0.10 + 2*0.10 + 0.05 = 0.35; min payoff = 1 → edge 0.65.
    assert any(a.kind == "BUTTERFLY" for a in arbs)


# ============================================================
# Executor lifecycle — including new exits
# ============================================================

def _fired_signal(side="BUY_YES", strike: Strike | None = None, spx: float = 7410,
                  fired_at=None, mins_left=45.0) -> SignalEvent:
    s = strike or _strike(7395, yes_ask=0.55, no_ask=0.40)
    return SignalEvent(
        fired=True,
        reason="SIGNAL_FIRED",
        side=side,
        strike=s,
        spx=spx,
        spx_open=7400,
        yes_ask=s.yes_ask,
        no_ask=s.no_ask,
        fair_p_up=0.62,
        lag_gap=0.07,
        bracket_cost=0.95,
        minutes_remaining=mins_left,
        fired_at_epoch=fired_at if fired_at is not None else time.time(),
    )


def test_executor_phase1_fills_on_signal(tmp_path):
    cfg = SPBracketConfig(bracket_log=str(tmp_path / "bracket.jsonl"))
    ex = PaperBracketExecutor(cfg)
    pos = ex.on_signal(_fired_signal())
    assert pos is not None
    assert pos.phase == Phase.PHASE1_FILLED
    assert pos.p1_fill_price == 0.55


def test_executor_phase2_arm_then_lock(tmp_path):
    cfg = SPBracketConfig(bracket_log=str(tmp_path / "bracket.jsonl"), hard_exit_enabled=False)
    ex = PaperBracketExecutor(cfg)
    pos = ex.on_signal(_fired_signal())
    ex.on_market_update(_strike(7395, yes_ask=0.65, no_ask=0.30), spx_now=7410)
    assert pos.phase == Phase.PHASE2_ARMED
    ex.on_market_update(_strike(7395, yes_ask=0.63, no_ask=0.32), spx_now=7410)
    assert pos.phase == Phase.BRACKET_LOCKED


def test_executor_hard_exit_on_adverse_move(tmp_path):
    cfg = SPBracketConfig(
        bracket_log=str(tmp_path / "bracket.jsonl"),
        hard_exit_enabled=True,
        hard_exit_adverse_move_pct=0.001,    # 0.1 %
    )
    ex = PaperBracketExecutor(cfg)
    pos = ex.on_signal(_fired_signal())   # BUY_YES, expects SPX up
    # SPX moves DOWN substantially.
    adverse = _strike(7395, yes_ask=0.40, no_ask=0.60)
    ex.on_market_update(adverse, spx_now=7390)
    assert pos.phase == Phase.EXITED
    assert "HARD_EXIT" in pos.exit_reason


def test_executor_time_stop_fires_near_window_close(tmp_path):
    cfg = SPBracketConfig(
        bracket_log=str(tmp_path / "bracket.jsonl"),
        time_stop_enabled=True,
        time_stop_minutes_before_close=2.0,
        hard_exit_enabled=False,
    )
    ex = PaperBracketExecutor(cfg)
    sig = _fired_signal(mins_left=30.0)
    pos = ex.on_signal(sig)
    # Advance clock to <2min before close.
    close_ts = pos.window_close_epoch
    ex.on_market_update(_strike(7395, yes_ask=0.55, no_ask=0.40),
                        now_epoch=close_ts - 60,
                        spx_now=7410)
    assert pos.phase == Phase.EXITED
    assert "TIME_STOP" in pos.exit_reason


def test_executor_settles_with_yes_payoff_when_close_above_strike(tmp_path):
    cfg = SPBracketConfig(
        bracket_log=str(tmp_path / "bracket.jsonl"),
        kalshi_fee_cap_per_contract=0.0,
        hard_exit_enabled=False,
    )
    ex = PaperBracketExecutor(cfg)
    pos = ex.on_signal(_fired_signal())
    ex.on_market_update(_strike(7395, yes_ask=0.65, no_ask=0.30), spx_now=7410)
    ex.on_market_update(_strike(7395, yes_ask=0.63, no_ask=0.32), spx_now=7410)
    settled = ex.on_window_close(spx_close=7420.0)
    p = settled[0]
    # YES paid 1 - 0.55 = 0.45; NO leg paid 0 - 0.32 = -0.32 → net 0.13/contract
    expected_per = (1.0 - 0.55) + (0.0 - 0.32)
    assert p.pnl == pytest.approx(expected_per * cfg.contracts_per_bracket, abs=1e-6)


def test_executor_unlocked_phase1_loses_full_premium_on_wrong_side(tmp_path):
    cfg = SPBracketConfig(
        bracket_log=str(tmp_path / "bracket.jsonl"),
        kalshi_fee_cap_per_contract=0.0,
        hard_exit_enabled=False,
    )
    ex = PaperBracketExecutor(cfg)
    pos = ex.on_signal(_fired_signal())
    settled = ex.on_window_close(spx_close=7380.0)
    p = settled[0]
    assert "phase2_never_locked" in p.notes
    assert p.pnl == pytest.approx(-0.55 * cfg.contracts_per_bracket, abs=1e-6)


def test_executor_max_concurrent_blocks_second_signal(tmp_path):
    cfg = SPBracketConfig(bracket_log=str(tmp_path / "bracket.jsonl"), max_concurrent_brackets=1)
    ex = PaperBracketExecutor(cfg)
    assert ex.on_signal(_fired_signal()) is not None
    s2 = _strike(7420, yes_ask=0.55, no_ask=0.40)
    assert ex.on_signal(_fired_signal(strike=s2)) is None


# ============================================================
# Config presets — Nasdaq
# ============================================================

def test_make_nasdaq_config_targets_ndx_series():
    cfg = make_nasdaq_config()
    assert cfg.lane == "ndx"
    assert cfg.series_ticker == "KXNASDAQ100U"
    assert cfg.spx_symbol == "^NDX"
    assert cfg.futures_symbol == "NQ=F"
