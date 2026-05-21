"""Offline tests for the distributional-portfolio module.

Covers signal math (divergence, Kelly sizing, constraints, side picking),
executor lifecycle (entry, settlement, PnL math), and the replay engine
on a synthetic event with a known answer.
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from src.sp500_bracket.config import SPBracketConfig
from src.sp500_bracket.historical_fetcher import (
    Candle,
    EventHistory,
    StrikeHistory,
)
from src.sp500_bracket.portfolio_backtest import replay_portfolio_event
from src.sp500_bracket.portfolio_executor import (
    PortfolioExecutor,
    PortfolioPhase,
)
from src.sp500_bracket.portfolio_signal import (
    PortfolioSignal,
    PortfolioSignalEvaluator,
    StrikeEdge,
)
from src.sp500_bracket.types import Bar, Strike


def _strike(floor: float, yes_ask: float = 0.50, no_ask: float = 0.50, yb=None) -> Strike:
    if yb is None:
        yb = max(0.0, yes_ask - 0.01)
    return Strike(
        ticker=f"T{floor - 0.0001:.4f}",
        floor_strike=floor,
        yes_bid=yb,
        yes_ask=yes_ask,
        no_bid=max(0.0, no_ask - 0.01),
        no_ask=no_ask,
    )


def _candle(end_ts: int, yb: float, ya: float, vol: float = 0.0) -> Candle:
    c = Candle(
        end_ts=end_ts, yes_bid_open=yb, yes_bid_close=yb, yes_bid_high=yb, yes_bid_low=yb,
        yes_ask_open=ya, yes_ask_close=ya, yes_ask_high=ya, yes_ask_low=ya,
        volume=vol,
    )
    c.has_quote = ya > 0 or yb > 0
    c.has_trade = vol > 0
    return c


def _cfg(**overrides) -> SPBracketConfig:
    defaults = dict(
        portfolio_enabled=True,
        portfolio_bankroll_usd=1000.0,
        portfolio_kelly_fraction=0.25,
        portfolio_min_edge=0.02,
        portfolio_min_seconds_remaining=60.0,
        portfolio_max_contracts_per_strike=25,
        portfolio_max_strikes_per_window=12,
        portfolio_max_gross_notional=250.0,
        kalshi_fee_cap_per_contract=0.01,
        seasonality_enabled=False,
        news_blackouts_enabled=False,
        portfolio_log="/tmp/portfolio_test.jsonl",
    )
    defaults.update(overrides)
    return SPBracketConfig(**defaults)


# ============================================================
# Signal evaluator — basic gates
# ============================================================

def test_signal_rejects_when_no_ladder():
    ev = PortfolioSignalEvaluator(_cfg())
    sig = ev.evaluate(ladder=[], spx_now=7400, window_close_epoch=int(time.time()) + 3600)
    assert sig.rejection_reason == "NO_LADDER"
    assert sig.chosen == []


def test_signal_rejects_when_time_gate_fails():
    cfg = _cfg(portfolio_min_seconds_remaining=600)
    ev = PortfolioSignalEvaluator(cfg)
    now = 1_000_000
    sig = ev.evaluate(ladder=[_strike(7400)], spx_now=7400,
                      window_close_epoch=now + 120, now_epoch=now)
    assert sig.rejection_reason == "TIME_GATE_FAIL"


# ============================================================
# Signal evaluator — divergence + Kelly math
# ============================================================

def test_signal_buys_yes_when_market_underprices_above_strike():
    # SPX at 7440 with 40 minutes left. Strike at 7400 with YES quoted at
    # 0.40 (cheap). GBM should give P(S_T ≥ 7400) >> 0.40 since SPX is
    # well above the strike.
    cfg = _cfg(portfolio_min_edge=0.01, portfolio_max_strikes_per_window=5)
    ev = PortfolioSignalEvaluator(cfg)
    # Tiny per-sec vol → fair_p_up very close to 1.
    ev.update_per_second_vol(1e-7)
    now = 1_000_000
    s = _strike(7400, yes_ask=0.40, no_ask=0.62)  # underpriced YES
    sig = ev.evaluate(
        ladder=[s],
        spx_now=7440,
        window_close_epoch=now + 40 * 60,
        now_epoch=now,
    )
    assert len(sig.chosen) == 1
    c = sig.chosen[0]
    assert c.side == "BUY_YES"
    assert c.edge > 0.0
    assert c.contracts >= 1


def test_signal_buys_no_when_market_underprices_below_strike():
    # SPX at 7360 with 40 minutes left, strike 7400 (above SPX). NO is
    # underpriced at 0.40 (real prob of S_T < 7400 close to 1).
    cfg = _cfg(portfolio_min_edge=0.01, portfolio_max_strikes_per_window=5)
    ev = PortfolioSignalEvaluator(cfg)
    ev.update_per_second_vol(1e-7)
    now = 1_000_000
    s = _strike(7400, yes_ask=0.62, no_ask=0.40)
    sig = ev.evaluate(
        ladder=[s], spx_now=7360, window_close_epoch=now + 40 * 60, now_epoch=now,
    )
    assert len(sig.chosen) == 1
    assert sig.chosen[0].side == "BUY_NO"


def test_signal_skips_strikes_below_min_edge():
    # SPX sits right on the strike with realistic vol → model P ≈ 0.5, so
    # neither YES (0.55) nor NO (0.45) clears a 20¢ edge bar.
    cfg = _cfg(portfolio_min_edge=0.20)   # very high bar
    ev = PortfolioSignalEvaluator(cfg)   # default (realistic) vol
    now = 1_000_000
    s = _strike(7400, yes_ask=0.55, no_ask=0.45)
    sig = ev.evaluate(ladder=[s], spx_now=7400, window_close_epoch=now + 30 * 60, now_epoch=now)
    assert sig.chosen == []


def test_signal_kelly_haircut_reduces_size_vs_full():
    # Same edge with kelly_fraction=1.0 should size more than 0.1.
    base_kwargs = dict(portfolio_min_edge=0.01, portfolio_max_strikes_per_window=5,
                       portfolio_max_gross_notional=10000)
    cfg_quarter = _cfg(portfolio_kelly_fraction=0.25, **base_kwargs)
    cfg_full = _cfg(portfolio_kelly_fraction=1.0, **base_kwargs)
    ev_q = PortfolioSignalEvaluator(cfg_quarter)
    ev_f = PortfolioSignalEvaluator(cfg_full)
    ev_q.update_per_second_vol(1e-7)
    ev_f.update_per_second_vol(1e-7)
    now = 1_000_000
    s = _strike(7400, yes_ask=0.30, no_ask=0.71)   # heavily underpriced YES
    sig_q = ev_q.evaluate(ladder=[s], spx_now=7440, window_close_epoch=now + 30 * 60, now_epoch=now)
    sig_f = ev_f.evaluate(ladder=[s], spx_now=7440, window_close_epoch=now + 30 * 60, now_epoch=now)
    assert sig_q.chosen and sig_f.chosen
    assert sig_f.chosen[0].contracts >= sig_q.chosen[0].contracts


def test_signal_caps_at_max_contracts_per_strike():
    cfg = _cfg(portfolio_max_contracts_per_strike=3,
               portfolio_kelly_fraction=1.0,
               portfolio_bankroll_usd=100_000,
               portfolio_max_gross_notional=10_000)
    ev = PortfolioSignalEvaluator(cfg)
    ev.update_per_second_vol(1e-7)
    now = 1_000_000
    s = _strike(7400, yes_ask=0.30, no_ask=0.71)
    sig = ev.evaluate(ladder=[s], spx_now=7440, window_close_epoch=now + 30 * 60, now_epoch=now)
    assert sig.chosen[0].contracts == 3


def test_signal_caps_at_max_strikes_per_window():
    cfg = _cfg(portfolio_max_strikes_per_window=2, portfolio_max_gross_notional=10000)
    ev = PortfolioSignalEvaluator(cfg)
    ev.update_per_second_vol(1e-7)
    now = 1_000_000
    ladder = [
        _strike(7300, yes_ask=0.30, no_ask=0.71),  # very underpriced YES
        _strike(7350, yes_ask=0.32, no_ask=0.69),  # very underpriced YES
        _strike(7400, yes_ask=0.34, no_ask=0.67),  # very underpriced YES
    ]
    sig = ev.evaluate(ladder=ladder, spx_now=7440, window_close_epoch=now + 30 * 60, now_epoch=now)
    assert len(sig.chosen) == 2


def test_signal_caps_at_gross_notional():
    cfg = _cfg(portfolio_max_gross_notional=50.0, portfolio_max_strikes_per_window=10,
               portfolio_max_contracts_per_strike=100,
               portfolio_kelly_fraction=1.0,
               portfolio_bankroll_usd=10_000)
    ev = PortfolioSignalEvaluator(cfg)
    ev.update_per_second_vol(1e-7)
    now = 1_000_000
    ladder = [_strike(7300 + i * 25, yes_ask=0.30, no_ask=0.71) for i in range(5)]
    sig = ev.evaluate(ladder=ladder, spx_now=7440, window_close_epoch=now + 30 * 60, now_epoch=now)
    assert sig.gross_notional_dollars <= 50.0 + 1e-6


def test_signal_skips_unquoted_strikes():
    cfg = _cfg(portfolio_min_edge=0.01)
    ev = PortfolioSignalEvaluator(cfg)
    ev.update_per_second_vol(1e-7)
    now = 1_000_000
    ladder = [
        Strike(ticker="T1", floor_strike=7400, yes_bid=0, yes_ask=0, no_bid=0, no_ask=0),
        _strike(7350, yes_ask=0.30, no_ask=0.71),
    ]
    sig = ev.evaluate(ladder=ladder, spx_now=7440, window_close_epoch=now + 30 * 60, now_epoch=now)
    # Only the quoted strike should contribute a candidate.
    assert len(sig.chosen) == 1
    assert sig.chosen[0].strike.ticker != "T1"


def test_signal_skips_near_one_quotes():
    # yes_ask ≥ 0.97 has no room for upside — skip even if model says higher.
    cfg = _cfg(portfolio_min_edge=0.01)
    ev = PortfolioSignalEvaluator(cfg)
    ev.update_per_second_vol(1e-7)
    now = 1_000_000
    s = _strike(7300, yes_ask=0.98, no_ask=0.05)
    sig = ev.evaluate(ladder=[s], spx_now=7440, window_close_epoch=now + 30 * 60, now_epoch=now)
    # YES side blocked. NO side has (1 - 0.99..) - 0.05 - 0.01 ≈ negative.
    assert sig.chosen == []


# ============================================================
# Executor lifecycle
# ============================================================

def _fired_signal_for(strikes, side="BUY_YES") -> PortfolioSignal:
    """Construct a signal whose `chosen` list opens the given strikes."""
    chosen = [
        StrikeEdge(
            strike=s,
            side=side,
            p_model=0.70 if side == "BUY_YES" else 0.30,
            p_paid=s.yes_ask if side == "BUY_YES" else s.no_ask,
            edge=0.10,
            full_kelly_fraction=0.10,
            sized_kelly_fraction=0.025,
            contracts=5,
            dollars_at_risk=5 * (s.yes_ask if side == "BUY_YES" else s.no_ask),
        )
        for s in strikes
    ]
    return PortfolioSignal(
        ts=time.time(),
        spx=7440,
        window_close_epoch=int(time.time()) + 1800,
        per_second_vol=1e-7,
        seasonality_mult=1.0,
        chosen=chosen,
    )


def test_executor_opens_one_position_per_strike(tmp_path):
    cfg = _cfg(portfolio_log=str(tmp_path / "p.jsonl"))
    ex = PortfolioExecutor(cfg)
    sig = _fired_signal_for([_strike(7400, 0.40, 0.62), _strike(7425, 0.30, 0.71)])
    opened = ex.on_signal(sig, event_ticker="EV")
    assert len(opened) == 2
    assert ex.open_count() == 2


def test_executor_skips_dup_strike(tmp_path):
    cfg = _cfg(portfolio_log=str(tmp_path / "p.jsonl"))
    ex = PortfolioExecutor(cfg)
    s = _strike(7400, 0.40, 0.62)
    ex.on_signal(_fired_signal_for([s]), event_ticker="EV")
    # Second call on same strike should not double-open.
    opened = ex.on_signal(_fired_signal_for([s]), event_ticker="EV")
    assert opened == []
    assert ex.open_count() == 1


def test_executor_settles_yes_winner(tmp_path):
    cfg = _cfg(portfolio_log=str(tmp_path / "p.jsonl"), kalshi_fee_cap_per_contract=0.0)
    ex = PortfolioExecutor(cfg)
    s = _strike(7400, yes_ask=0.40, no_ask=0.62)
    ex.on_signal(_fired_signal_for([s]), event_ticker="EV")
    settled = ex.on_window_close(spx_close=7450.0, event_ticker="EV")
    p = settled[0]
    assert p.phase == PortfolioPhase.SETTLED
    # YES paid $1 (close above strike). PnL/contract = 1 - 0.40 = 0.60 × 5 = 3.0
    assert p.pnl == pytest.approx(0.60 * 5, abs=1e-6)


def test_executor_settles_yes_loser(tmp_path):
    cfg = _cfg(portfolio_log=str(tmp_path / "p.jsonl"), kalshi_fee_cap_per_contract=0.0)
    ex = PortfolioExecutor(cfg)
    s = _strike(7400, yes_ask=0.40, no_ask=0.62)
    ex.on_signal(_fired_signal_for([s]), event_ticker="EV")
    settled = ex.on_window_close(spx_close=7380.0, event_ticker="EV")
    # YES paid 0 → PnL/contract = -0.40 × 5 = -2.0
    assert settled[0].pnl == pytest.approx(-0.40 * 5, abs=1e-6)


def test_executor_settles_no_winner(tmp_path):
    cfg = _cfg(portfolio_log=str(tmp_path / "p.jsonl"), kalshi_fee_cap_per_contract=0.0)
    ex = PortfolioExecutor(cfg)
    s = _strike(7400, yes_ask=0.62, no_ask=0.40)
    ex.on_signal(_fired_signal_for([s], side="BUY_NO"), event_ticker="EV")
    settled = ex.on_window_close(spx_close=7380.0, event_ticker="EV")
    # Close < strike → NO pays $1; PnL = 1 - 0.40 = 0.60 × 5 = 3.0
    assert settled[0].pnl == pytest.approx(0.60 * 5, abs=1e-6)


def test_executor_only_settles_matching_event(tmp_path):
    cfg = _cfg(portfolio_log=str(tmp_path / "p.jsonl"))
    ex = PortfolioExecutor(cfg)
    s = _strike(7400, 0.40, 0.62)
    ex.on_signal(_fired_signal_for([s]), event_ticker="EV_A")
    settled = ex.on_window_close(spx_close=7450, event_ticker="EV_B")
    assert settled == []
    assert ex.open_count() == 1


# ============================================================
# Replay engine end-to-end on a synthetic event
# ============================================================

def _build_synthetic_event(open_epoch, close_epoch, *, base_spx=7400.0):
    history = EventHistory(event_ticker="SYN", series_ticker="SYN",
                           open_epoch=open_epoch, close_epoch=close_epoch)
    # Two strikes, with stale (underpriced) YES at the lower one.
    for sh_floor, ya, yb in [(7350.0, 0.35, 0.33), (7400.0, 0.45, 0.43)]:
        sh = StrikeHistory(ticker=f"T{sh_floor}", floor_strike=sh_floor)
        for ts in range(open_epoch + 60, close_epoch + 1, 60):
            sh.candles[ts] = _candle(ts, yb, ya, vol=1.0)
        history.strikes[sh.ticker] = sh
    bars = [Bar(epoch=ts, close=base_spx + (ts - open_epoch) / 60.0)
            for ts in range(open_epoch, close_epoch + 1, 60)]
    return history, bars


def test_replay_portfolio_event_opens_positions_and_settles(tmp_path):
    cfg = _cfg(
        portfolio_log=str(tmp_path / "rp.jsonl"),
        portfolio_min_edge=0.01,
        portfolio_min_seconds_remaining=60.0,
        portfolio_kelly_fraction=0.25,
        portfolio_max_gross_notional=500.0,
        kalshi_fee_cap_per_contract=0.0,
    )
    open_epoch = 1_700_000_000
    close_epoch = open_epoch + 60 * 60
    history, bars = _build_synthetic_event(open_epoch, close_epoch, base_spx=7430.0)
    result = replay_portfolio_event(history, bars, cfg, per_second_vol=1e-7)
    assert result.positions_opened >= 1
    assert result.contracts_total >= 1
    # SPX ends at 7430+59 ≈ 7489 → above both strikes → YES_payoff=1 on both.
    # Underpriced YES positions should be profitable.
    assert result.pnl_total > 0
