"""Offline tests for the S&P 500 bracket signal + executor logic.

Uses synthetic strikes / mock prices — no live API calls.
"""
from __future__ import annotations

import time

import pytest

from src.sp500_bracket.config import SPBracketConfig
from src.sp500_bracket.executor import PaperBracketExecutor, Phase
from src.sp500_bracket.types import Strike, pick_atm_strike
from src.sp500_bracket.signal import SPSignalEvaluator, SignalEvent


def _strike(floor: float, yes_ask: float = 0.50, no_ask: float = 0.50) -> Strike:
    return Strike(
        ticker=f"KXINXU-TEST-T{floor - 0.0001:.4f}",
        floor_strike=floor,
        yes_bid=max(0.0, yes_ask - 0.01),
        yes_ask=yes_ask,
        no_bid=max(0.0, no_ask - 0.01),
        no_ask=no_ask,
    )


def test_pick_atm_returns_closest_quoted_strike():
    strikes = [
        _strike(7300, 0.10, 0.90),
        _strike(7325, 0.50, 0.50),
        _strike(7350, 0.90, 0.10),
    ]
    chosen = pick_atm_strike(strikes, spx=7330)
    assert chosen is not None
    assert chosen.floor_strike == 7325


def test_pick_atm_skips_unquoted_strikes_when_others_exist():
    strikes = [
        _strike(7300, 0.0, 0.0),         # unquoted
        _strike(7325, 0.50, 0.50),       # quoted
    ]
    chosen = pick_atm_strike(strikes, spx=7301)  # closer to 7300, but unquoted
    assert chosen is not None
    assert chosen.floor_strike == 7325


def test_signal_no_window_state_returns_no_fire():
    cfg = SPBracketConfig()
    ev = SPSignalEvaluator(cfg)
    out = ev.evaluate(spx_now=7400, strike=_strike(7400))
    assert not out.fired
    assert out.reason == "NO_WINDOW_STATE"


def test_signal_time_gate_blocks_late_fires():
    cfg = SPBracketConfig()
    ev = SPSignalEvaluator(cfg)
    now = 1_000_000
    ev.on_window_open(now - 56 * 60, now + 4 * 60, spx_open=7400)  # 4 min left
    out = ev.evaluate(spx_now=7420, strike=_strike(7400), now_epoch=now)
    assert not out.fired
    assert out.reason == "TIME_GATE_FAIL"


def test_signal_asset_move_gate_blocks_flat_market():
    cfg = SPBracketConfig()
    ev = SPSignalEvaluator(cfg)
    now = 1_000_000
    ev.on_window_open(now - 10 * 60, now + 50 * 60, spx_open=7400)
    out = ev.evaluate(spx_now=7400.5, strike=_strike(7400), now_epoch=now)  # 0.007% move
    assert not out.fired
    assert out.reason == "ASSET_MOVE_INSUFFICIENT"


def test_signal_fires_when_all_gates_pass():
    cfg = SPBracketConfig(
        min_asset_move_pct=0.0001,
        lag_threshold=0.0,
        persistence_polls=1,
        kalshi_fee_cap_per_contract=0.0,
    )
    ev = SPSignalEvaluator(cfg)
    now = 1_000_000
    ev.on_window_open(now - 10 * 60, now + 50 * 60, spx_open=7400)
    # SPX moved up substantially; strike just below current → momentum YES.
    strike = _strike(7395, yes_ask=0.55, no_ask=0.40)
    out = ev.evaluate(spx_now=7410, strike=strike, now_epoch=now)
    assert out.fired, f"expected fire, got reason={out.reason}"
    assert out.side == "BUY_YES"
    assert out.fair_p_up > 0.55  # GBM says higher than market quote


def test_signal_cooldown_blocks_duplicate_same_side():
    cfg = SPBracketConfig(
        min_asset_move_pct=0.0001,
        lag_threshold=0.0,
        persistence_polls=1,
        kalshi_fee_cap_per_contract=0.0,
    )
    ev = SPSignalEvaluator(cfg)
    now = 1_000_000
    ev.on_window_open(now - 10 * 60, now + 50 * 60, spx_open=7400)
    strike = _strike(7395, yes_ask=0.55, no_ask=0.40)
    first = ev.evaluate(spx_now=7410, strike=strike, now_epoch=now)
    assert first.fired
    second = ev.evaluate(spx_now=7411, strike=strike, now_epoch=now + 5)
    assert not second.fired
    assert second.reason == "ALREADY_FIRED_THIS_WINDOW"


def test_signal_bracket_cost_gate_rejects_expensive_pair():
    cfg = SPBracketConfig(
        min_asset_move_pct=0.0001,
        lag_threshold=0.0,
        persistence_polls=1,
        max_bracket_cost=0.95,
        kalshi_fee_cap_per_contract=0.0,  # remove fee buffer for clean test
    )
    ev = SPSignalEvaluator(cfg)
    now = 1_000_000
    ev.on_window_open(now - 10 * 60, now + 50 * 60, spx_open=7400)
    strike = _strike(7395, yes_ask=0.55, no_ask=0.45)  # 1.00 combined
    out = ev.evaluate(spx_now=7410, strike=strike, now_epoch=now)
    assert not out.fired
    assert out.reason == "BRACKET_COST_TOO_HIGH"


# -------- executor lifecycle --------

def _fired_signal(side="BUY_YES", strike: Strike | None = None, spx: float = 7410) -> SignalEvent:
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
        minutes_remaining=45.0,
        fired_at_epoch=time.time(),
    )


def test_executor_phase1_fills_on_signal(tmp_path):
    cfg = SPBracketConfig(bracket_log=str(tmp_path / "bracket.jsonl"))
    ex = PaperBracketExecutor(cfg)
    sig = _fired_signal()
    pos = ex.on_signal(sig)
    assert pos is not None
    assert pos.phase == Phase.PHASE1_FILLED
    assert pos.p1_fill_price == 0.55
    assert pos.momentum_side == "BUY_YES"
    assert pos.opposite_side == "BUY_NO"


def test_executor_phase2_arm_then_lock(tmp_path):
    cfg = SPBracketConfig(bracket_log=str(tmp_path / "bracket.jsonl"))
    ex = PaperBracketExecutor(cfg)
    sig = _fired_signal()
    pos = ex.on_signal(sig)

    # Opposite NO drops below arm threshold (0.45 default).
    drop = _strike(7395, yes_ask=0.65, no_ask=0.40)
    ex.on_market_update(drop)
    assert pos.phase == Phase.PHASE2_ARMED

    # NO floor noted at 0.40; reclaim by +0.01 → lock.
    reclaim = _strike(7395, yes_ask=0.63, no_ask=0.42)
    ex.on_market_update(reclaim)
    assert pos.phase == Phase.BRACKET_LOCKED
    assert pos.p2_fill_price == 0.42


def test_executor_settles_with_yes_payoff_when_close_above_strike(tmp_path):
    cfg = SPBracketConfig(
        bracket_log=str(tmp_path / "bracket.jsonl"),
        kalshi_fee_cap_per_contract=0.0,
    )
    ex = PaperBracketExecutor(cfg)
    pos = ex.on_signal(_fired_signal())
    # Lock the bracket
    ex.on_market_update(_strike(7395, yes_ask=0.65, no_ask=0.40))
    ex.on_market_update(_strike(7395, yes_ask=0.63, no_ask=0.42))
    assert pos.phase == Phase.BRACKET_LOCKED

    settled = ex.on_window_close(spx_close=7420.0)
    assert len(settled) == 1
    p = settled[0]
    assert p.phase == Phase.SETTLED
    assert p.settled_yes_payoff == 1.0
    # YES leg paid 1 - 0.55 = 0.45; NO leg paid 0 - 0.42 = -0.42; net per contract = 0.03
    # Times 5 contracts = 0.15
    assert p.pnl == pytest.approx(0.03 * cfg.contracts_per_bracket, abs=1e-6)


def test_executor_settles_with_no_payoff_when_close_below_strike(tmp_path):
    cfg = SPBracketConfig(
        bracket_log=str(tmp_path / "bracket.jsonl"),
        kalshi_fee_cap_per_contract=0.0,
    )
    ex = PaperBracketExecutor(cfg)
    pos = ex.on_signal(_fired_signal())
    ex.on_market_update(_strike(7395, yes_ask=0.65, no_ask=0.40))
    ex.on_market_update(_strike(7395, yes_ask=0.63, no_ask=0.42))
    settled = ex.on_window_close(spx_close=7380.0)
    p = settled[0]
    # YES = 0 - 0.55 = -0.55; NO = 1 - 0.42 = 0.58; net = 0.03 per contract
    assert p.pnl == pytest.approx(0.03 * cfg.contracts_per_bracket, abs=1e-6)


def test_executor_unlocked_phase1_loses_full_premium_on_wrong_side(tmp_path):
    cfg = SPBracketConfig(
        bracket_log=str(tmp_path / "bracket.jsonl"),
        kalshi_fee_cap_per_contract=0.0,
    )
    ex = PaperBracketExecutor(cfg)
    pos = ex.on_signal(_fired_signal())
    # Never arms Phase 2 → settles unhedged.
    settled = ex.on_window_close(spx_close=7380.0)  # below strike, YES loses
    p = settled[0]
    assert "phase2_never_locked" in p.notes
    # YES leg loses 0.55 per contract.
    assert p.pnl == pytest.approx(-0.55 * cfg.contracts_per_bracket, abs=1e-6)


def test_executor_max_concurrent_blocks_second_signal(tmp_path):
    cfg = SPBracketConfig(
        bracket_log=str(tmp_path / "bracket.jsonl"),
        max_concurrent_brackets=1,
    )
    ex = PaperBracketExecutor(cfg)
    assert ex.on_signal(_fired_signal()) is not None
    # Different strike, but max_concurrent=1.
    s2 = _strike(7420, yes_ask=0.55, no_ask=0.40)
    sig2 = _fired_signal(strike=s2)
    assert ex.on_signal(sig2) is None
