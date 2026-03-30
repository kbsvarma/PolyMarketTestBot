from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone

import pytest

import src.bracket_executor as bracket_executor_module
from src.bracket_executor import BracketExecutor, BracketPhase, BracketPosition
from src.config import CryptoDirectionConfig
from src.fees import max_profitable_opposite_price
from src.models import BracketSignalEvent, OrderbookLevel, OrderbookSnapshot


class _DummyClient:
    def __init__(self) -> None:
        self.buy_calls: list[dict] = []
        self.sell_calls: list[dict] = []
        self.cancelled_order_ids: list[str] = []
        self.allowance_refresh_calls: list[str] = []
        self.refresh_live_order_session_calls = 0
        self.open_orders: list[dict] = []
        self.open_orders_sequence: list[list[dict]] = []
        self.positions: list[dict] = []
        self.positions_sequence: list[list[dict]] = []
        self.next_buy_errors: list[str] = []
        self.next_buy_results: list[dict] = []
        self.next_buy_result: dict = {
            "exchange_order_id": "test-order-1",
            "status": "MATCHED",
            "filled_size": 10.0,
            "average_fill_price": 0.58,
            "remaining_size": 0.0,
        }
        self.next_sell_result: dict = {
            "exchange_order_id": "test-sell-1",
            "status": "MATCHED",
            "filled_size": 10.0,
            "average_fill_price": 0.48,
            "remaining_size": 0.0,
        }
        self.next_sell_results: list[dict] = []
        self.next_sell_errors: list[str] = []
        self.orderbook = OrderbookSnapshot(
            token_id="yes-1",
            bids=[OrderbookLevel(price=0.58, size=20.0)],
            asks=[OrderbookLevel(price=0.58, size=20.0)],
        )

    async def place_buy_order(
        self,
        token_id: str,
        price: float,
        size: float,
        entry_style: str,
        client_order_id: str | None = None,
    ) -> dict:
        self.buy_calls.append(
            {
                "token_id": token_id,
                "price": price,
                "size": size,
                "entry_style": entry_style,
                "client_order_id": client_order_id,
            }
        )
        if self.next_buy_errors:
            raise RuntimeError(self.next_buy_errors.pop(0))
        if self.next_buy_results:
            result = dict(self.next_buy_results.pop(0))
            self.next_buy_result = dict(result)
            return result
        return dict(self.next_buy_result)

    async def place_sell_order(
        self,
        token_id: str,
        price: float,
        size: float,
        entry_style: str,
        client_order_id: str | None = None,
        *,
        refresh_allowance: bool = True,
    ) -> dict:
        self.sell_calls.append(
            {
                "token_id": token_id,
                "price": price,
                "size": size,
                "entry_style": entry_style,
                "client_order_id": client_order_id,
                "refresh_allowance": refresh_allowance,
            }
        )
        if self.next_sell_errors:
            raise RuntimeError(self.next_sell_errors.pop(0))
        if self.next_sell_results:
            result = dict(self.next_sell_results.pop(0))
            self.next_sell_result = dict(result)
            return result
        return dict(self.next_sell_result)

    async def get_order_status(self, exchange_order_id: str) -> dict:
        if exchange_order_id.startswith("test-sell"):
            return dict(self.next_sell_result)
        return dict(self.next_buy_result)

    async def get_orderbook(self, token_id: str) -> OrderbookSnapshot:
        return self.orderbook

    async def get_open_orders(self) -> list[dict]:
        if self.open_orders_sequence:
            return list(self.open_orders_sequence.pop(0))
        return list(self.open_orders)

    async def get_positions(self) -> list[dict]:
        if self.positions_sequence:
            return list(self.positions_sequence.pop(0))
        return list(self.positions)

    async def ensure_token_sell_allowance(self, token_id: str) -> dict:
        self.allowance_refresh_calls.append(token_id)
        return {"ok": True}

    async def refresh_live_order_session(self) -> dict:
        self.refresh_live_order_session_calls += 1
        return {"refreshed": True, "sdk_ready": True}

    async def cancel_order(self, order_id: str) -> dict:
        self.cancelled_order_ids.append(order_id)
        return {"cancelled": True, "order_id": order_id}


def _signal_event() -> BracketSignalEvent:
    return BracketSignalEvent(
        event_id="evt-1",
        fired_at=datetime(2026, 3, 19, 12, 0, tzinfo=timezone.utc),
        asset="BTC",
        window_open_ts=1_700_000_000,
        window_close_ts=1_700_000_300,
        minutes_remaining=3.5,
        mid_window_start=False,
        asset_open=84_000.0,
        asset_current=84_420.0,
        asset_move_pct=0.005,
        momentum_side="YES",
        momentum_price=0.58,
        opposite_price=0.41,
        implied_momentum_price=0.63,
        lag_gap=0.05,
        chop_score=0.95,
        checkpoints=[],
        fee_at_momentum_price=0.01,
        fee_at_target_y=0.01,
        net_bracket_at_target=0.06,
        market_id="mkt-1",
        yes_token_id="yes-1",
        no_token_id="no-1",
        market_liquidity=1000.0,
        market_volume=500.0,
    )


def test_phase1_uses_fixed_configured_share_count(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)

    submitted = asyncio.run(executor.on_signal(_signal_event()))

    assert submitted is True
    assert len(client.buy_calls) == 1
    assert client.buy_calls[0]["size"] == 10.0

    positions = executor.active_positions()
    assert len(positions) == 1
    pos = positions[0]
    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.p1_shares == 10.0
    assert pos.p1_notional_usd == 5.8


def test_phase1_uses_exact_visible_depth_when_between_min_and_target(tmp_path) -> None:
    client = _DummyClient()
    client.orderbook = OrderbookSnapshot(
        token_id="yes-1",
        bids=[OrderbookLevel(price=0.58, size=20.0)],
        asks=[OrderbookLevel(price=0.59, size=7.4)],
    )
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        min_bracket_shares=5.0,
        phase1_max_chase_cents=0.01,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)

    submitted = asyncio.run(executor.on_signal(_signal_event()))

    assert submitted is True
    assert len(client.buy_calls) == 1
    assert client.buy_calls[0]["size"] == 7.4
    pos = executor.active_positions()[0]
    assert pos.p1_shares == 7.4
    assert pos.p1_initial_shares == 7.4


def test_phase1_skips_when_visible_depth_below_minimum(tmp_path) -> None:
    client = _DummyClient()
    client.orderbook = OrderbookSnapshot(
        token_id="yes-1",
        bids=[OrderbookLevel(price=0.58, size=20.0)],
        asks=[OrderbookLevel(price=0.59, size=4.9)],
    )
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        min_bracket_shares=5.0,
        phase1_max_chase_cents=0.01,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)

    submitted = asyncio.run(executor.on_signal(_signal_event()))

    assert submitted is False
    assert client.buy_calls == []
    summary = executor.take_window_summary(1_700_000_000, "BTC")
    assert summary is not None
    assert summary["phase"] == "PHASE1_NOT_FILLED"


def test_phase1_follow_taker_uses_configured_chase_limit(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.01,
        min_bracket_shares=1.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)

    submitted = asyncio.run(executor.on_signal(_signal_event()))

    assert submitted is True
    assert len(client.buy_calls) == 1
    assert client.buy_calls[0]["price"] == 0.59


def test_phase1_request_exception_reconciles_from_positions(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_buy_errors = [
        "Real live order placement failed: signature_type=1:py_clob_client.exceptions.PolyApiException:"
        "PolyApiException[status_code=None, error_message=Request exception!]"
    ]
    client.positions_sequence = [
        [],
        [{
            "market_id": "mkt-1",
            "token_id": "yes-1",
            "size": 5.0,
            "avg_price": 0.56,
        }],
    ]
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        min_bracket_shares=1.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    executor._AMBIGUOUS_PHASE1_RECONCILE_SECONDS = 0.01
    executor._AMBIGUOUS_PHASE1_RECONCILE_POLL_SECONDS = 0.001

    async def _fast_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(bracket_executor_module.asyncio, "sleep", _fast_sleep)

    submitted = asyncio.run(executor.on_signal(_signal_event()))

    assert submitted is True
    assert client.refresh_live_order_session_calls == 1
    positions = executor.active_positions()
    assert len(positions) == 1
    pos = positions[0]
    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.p1_fill_price == pytest.approx(0.56)
    assert pos.p1_shares == pytest.approx(5.0)


def test_phase1_follow_taker_does_not_chase_above_entry_band_high(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.01,
        entry_range_high=0.63,
        min_bracket_shares=1.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    event = _signal_event().model_copy(update={"momentum_price": 0.63})

    submitted = asyncio.run(executor.on_signal(event))

    assert submitted is True
    assert len(client.buy_calls) == 1
    assert client.buy_calls[0]["price"] == 0.63


def test_phase1_follow_taker_partial_uses_confirmed_fill_price_and_size(tmp_path) -> None:
    client = _DummyClient()
    client.orderbook = OrderbookSnapshot(
        token_id="yes-1",
        bids=[OrderbookLevel(price=0.49, size=20.0)],
        asks=[OrderbookLevel(price=0.54, size=20.0)],
    )
    client.next_buy_result = {
        "exchange_order_id": "test-order-partial-entry",
        "status": "MATCHED",
        "filled_size": 5.51,
        "average_fill_price": 0.49,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_entry_style="FOLLOW_TAKER_PARTIAL",
        phase1_shares=5.0,
        min_bracket_shares=3.0,
        entry_range_high=0.60,
        phase1_max_chase_cents=0.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    event = _signal_event().model_copy(update={"momentum_price": 0.54})

    submitted = asyncio.run(executor.on_signal(event))

    assert submitted is True
    pos = executor.active_positions()[0]
    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.p1_price == pytest.approx(0.54, abs=1e-6)
    assert pos.p1_fill_price == pytest.approx(0.49, abs=1e-6)
    assert pos.p1_shares == pytest.approx(5.51, abs=1e-6)
    assert pos.p1_initial_shares == pytest.approx(5.51, abs=1e-6)


def test_phase1_follow_taker_partial_falls_back_from_five_to_three_on_no_match(tmp_path) -> None:
    client = _DummyClient()
    client.orderbook = OrderbookSnapshot(
        token_id="yes-1",
        bids=[OrderbookLevel(price=0.53, size=20.0)],
        asks=[OrderbookLevel(price=0.54, size=20.0)],
    )
    client.next_buy_errors = [
        "Real live order placement failed: no orders found to match with FAK order",
    ]
    client.next_buy_results = [
        {
            "exchange_order_id": "test-order-fallback-3",
            "status": "MATCHED",
            "filled_size": 3.0,
            "average_fill_price": 0.54,
            "remaining_size": 0.0,
        }
    ]
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_entry_style="FOLLOW_TAKER_PARTIAL",
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_liquidity_fallback_shares=3.0,
        min_bracket_shares=3.0,
        entry_range_high=0.59,
        phase1_max_chase_cents=0.02,
        phase1_follow_taker_retry_attempts=0,
        phase1_follow_taker_retry_delay_seconds=0.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    event = _signal_event().model_copy(update={"momentum_price": 0.54})

    submitted = asyncio.run(executor.on_signal(event))

    assert submitted is True
    assert len(client.buy_calls) == 2
    assert client.buy_calls[0]["size"] == pytest.approx(5.0)
    assert client.buy_calls[1]["size"] == pytest.approx(3.0)
    pos = executor.active_positions()[0]
    assert pos.p1_shares == pytest.approx(3.0)
    assert pos.p1_initial_shares == pytest.approx(3.0)


def test_phase1_follow_taker_lag_capture_can_lift_two_cents_but_stays_below_62(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        phase1_max_chase_cents=0.02,
        entry_range_high=0.61,
        min_bracket_shares=1.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    event = _signal_event().model_copy(update={"momentum_price": 0.59, "entry_model": "lag"})

    submitted = asyncio.run(executor.on_signal(event))

    assert submitted is True
    assert len(client.buy_calls) == 1
    assert client.buy_calls[0]["price"] == 0.61


def test_band_touch_phase1_chase_stays_inside_band_cap(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        phase1_max_chase_cents=0.02,
        entry_range_high=0.68,
        immediate_band_entry_enabled=True,
        immediate_band_entry_high=0.61,
        min_bracket_shares=1.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    event = _signal_event().model_copy(update={"entry_model": "band_touch", "momentum_price": 0.59})

    submitted = asyncio.run(executor.on_signal(event))

    assert submitted is True
    assert len(client.buy_calls) == 1
    assert client.buy_calls[0]["price"] == 0.61


def test_phase1_is_not_credited_when_follow_taker_does_not_fill(tmp_path) -> None:
    client = _DummyClient()
    client.next_buy_result = {
        "exchange_order_id": "test-order-2",
        "status": "CANCELLED",
        "filled_size": 0.0,
        "average_fill_price": 0.0,
        "remaining_size": 10.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)

    submitted = asyncio.run(executor.on_signal(_signal_event()))

    assert submitted is False
    assert executor.active_positions() == []
    summary = executor.take_window_summary(1_700_000_000, "BTC")
    assert summary is not None
    assert summary["phase"] == "PHASE1_NOT_FILLED"
    assert summary["phase1_filled"] is False
    assert summary["actual_pnl_usd"] == 0.0
    assert summary["p1_shares"] == 10.0


def test_phase1_follow_taker_retries_once_after_fok_error_and_fills(tmp_path) -> None:
    client = _DummyClient()
    client.next_buy_errors = [
        "Real live order placement failed: order couldn't be fully filled. FOK orders are fully filled or killed.",
    ]
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        phase1_max_chase_cents=0.01,
        phase1_follow_taker_retry_attempts=1,
        phase1_follow_taker_retry_delay_seconds=0.0,
        phase1_follow_taker_retry_to_strategy_cap=True,
        entry_range_high=0.60,
        min_bracket_shares=1.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)

    submitted = asyncio.run(executor.on_signal(_signal_event()))

    assert submitted is True
    assert len(client.buy_calls) == 2
    assert client.buy_calls[0]["price"] == 0.59
    assert client.buy_calls[1]["price"] == 0.60
    positions = executor.active_positions()
    assert len(positions) == 1
    assert positions[0].phase == BracketPhase.PHASE1_FILLED


def test_restart_rebuilds_window_entry_count_and_blocks_same_window_reentry(tmp_path) -> None:
    audit_path = tmp_path / "bracket_trades.jsonl"

    client1 = _DummyClient()
    cfg1 = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        min_bracket_shares=1.0,
        max_entries_per_window=1,
        bracket_audit_log_path=str(audit_path),
    )
    executor1 = BracketExecutor(cfg1, client1)

    first_event = _signal_event()
    submitted = asyncio.run(executor1.on_signal(first_event))

    assert submitted is True
    assert len(client1.buy_calls) == 1

    client2 = _DummyClient()
    cfg2 = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        min_bracket_shares=1.0,
        max_entries_per_window=1,
        bracket_audit_log_path=str(audit_path),
    )
    executor2 = BracketExecutor(cfg2, client2)

    second_event = first_event.model_copy(
        update={
            "event_id": "evt-2",
            "momentum_side": "NO",
            "momentum_price": 0.54,
            "opposite_price": 0.47,
        }
    )

    submitted = asyncio.run(executor2.on_signal(second_event))

    assert submitted is False
    assert client2.buy_calls == []
    assert executor2._window_entry_count["BTC_1700000000"] == 1


def test_phase1_follow_taker_steps_down_to_min_block_after_fok_error(tmp_path) -> None:
    client = _DummyClient()
    client.next_buy_errors = [
        "Real live order placement failed: order couldn't be fully filled. FOK orders are fully filled or killed.",
    ]
    client.next_buy_result = {
        "exchange_order_id": "test-order-stepdown",
        "status": "MATCHED",
        "filled_size": 5.0,
        "average_fill_price": 0.59,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        min_bracket_shares=5.0,
        phase1_max_chase_cents=0.01,
        phase1_follow_taker_retry_attempts=0,
        phase1_follow_taker_retry_delay_seconds=0.0,
        phase1_follow_taker_retry_to_strategy_cap=False,
        entry_range_high=0.63,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)

    submitted = asyncio.run(executor.on_signal(_signal_event()))

    assert submitted is True
    assert len(client.buy_calls) == 2
    assert client.buy_calls[0]["size"] == 10.0
    assert client.buy_calls[1]["size"] == 5.0
    assert client.buy_calls[0]["price"] == 0.59
    assert client.buy_calls[1]["price"] == 0.59
    positions = executor.active_positions()
    assert len(positions) == 1
    assert positions[0].phase == BracketPhase.PHASE1_FILLED
    assert positions[0].p1_shares == 5.0
    assert positions[0].p1_fill_price == 0.59


def test_phase1_follow_taker_request_exception_fails_safe_without_blind_retry(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_buy_errors = [
        "Real live order placement failed: signature_type=1:PolyApiException[status_code=None, error_message=Request exception!]",
    ]
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        phase1_max_chase_cents=0.01,
        phase1_follow_taker_retry_attempts=1,
        phase1_follow_taker_retry_delay_seconds=5.0,
        phase1_follow_taker_retry_to_strategy_cap=True,
        entry_range_high=0.60,
        min_bracket_shares=1.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    sleep_calls: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    monkeypatch.setattr("src.bracket_executor.asyncio.sleep", _fake_sleep)

    submitted = asyncio.run(executor.on_signal(_signal_event()))

    assert submitted is False
    assert len(client.buy_calls) == 1
    assert client.refresh_live_order_session_calls == 1
    assert sleep_calls
    assert all(delay == pytest.approx(1.0) for delay in sleep_calls)
    assert 5.0 not in sleep_calls
    assert executor.active_positions() == []


def test_phase1_request_exception_recovers_from_reconciled_position(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_buy_errors = [
        "Real live order placement failed: signature_type=1:PolyApiException[status_code=None, error_message=Request exception!]",
    ]
    client.positions = [
        {
            "market_id": "mkt-1",
            "token_id": "yes-1",
            "quantity": 5.0,
            "avg_price": 0.59,
        }
    ]
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        phase1_max_chase_cents=0.01,
        phase1_follow_taker_retry_attempts=1,
        phase1_follow_taker_retry_delay_seconds=5.0,
        phase1_follow_taker_retry_to_strategy_cap=True,
        entry_range_high=0.60,
        min_bracket_shares=1.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    sleep_calls: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    monkeypatch.setattr("src.bracket_executor.asyncio.sleep", _fake_sleep)

    submitted = asyncio.run(executor.on_signal(_signal_event()))

    assert submitted is True
    assert len(client.buy_calls) == 1
    assert client.refresh_live_order_session_calls == 1
    assert sleep_calls == []
    positions = executor.active_positions()
    assert len(positions) == 1
    assert positions[0].phase == BracketPhase.PHASE1_FILLED
    assert positions[0].p1_fill_price == 0.59


def test_phase1_follow_taker_skips_when_fresh_book_is_no_longer_marketable(tmp_path) -> None:
    client = _DummyClient()
    client.next_buy_errors = [
        "Real live order placement failed: order couldn't be fully filled. FOK orders are fully filled or killed.",
    ]
    client.orderbook = OrderbookSnapshot(
        token_id="yes-1",
        bids=[OrderbookLevel(price=0.58, size=20.0)],
        asks=[OrderbookLevel(price=0.62, size=2.0)],
    )
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        phase1_max_chase_cents=0.01,
        phase1_follow_taker_retry_attempts=1,
        phase1_follow_taker_retry_delay_seconds=0.0,
        phase1_follow_taker_retry_to_strategy_cap=True,
        entry_range_high=0.60,
        min_bracket_shares=1.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)

    submitted = asyncio.run(executor.on_signal(_signal_event()))

    assert submitted is False
    assert len(client.buy_calls) == 0
    summary = executor.take_window_summary(1_700_000_000, "BTC")
    assert summary is not None
    assert summary["phase"] == "PHASE1_NOT_FILLED"


def test_phase1_follow_taker_retry_uses_continuation_entry_ceiling(tmp_path) -> None:
    client = _DummyClient()
    client.next_buy_errors = [
        "Real live order placement failed: order couldn't be fully filled. FOK orders are fully filled or killed.",
    ]
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        phase1_max_chase_cents=0.01,
        phase1_follow_taker_retry_attempts=1,
        phase1_follow_taker_retry_delay_seconds=0.0,
        phase1_follow_taker_retry_to_strategy_cap=True,
        entry_range_high=0.63,
        continuation_max_momentum_price=0.61,
        min_bracket_shares=1.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    event = _signal_event().model_copy(update={"entry_model": "continuation"})

    submitted = asyncio.run(executor.on_signal(event))

    assert submitted is True
    assert len(client.buy_calls) == 2
    assert client.buy_calls[0]["price"] == 0.59
    assert client.buy_calls[1]["price"] == 0.61


def test_phase1_follow_taker_retries_after_thin_depth_if_best_ask_is_within_retry_ceiling(tmp_path) -> None:
    client = _DummyClient()
    client.orderbook = OrderbookSnapshot(
        token_id="yes-1",
        bids=[OrderbookLevel(price=0.58, size=20.0)],
        asks=[OrderbookLevel(price=0.60, size=10.0)],
    )
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        min_bracket_shares=5.0,
        phase1_max_chase_cents=0.01,
        phase1_follow_taker_retry_attempts=1,
        phase1_follow_taker_retry_delay_seconds=0.0,
        phase1_follow_taker_retry_to_strategy_cap=True,
        entry_range_high=0.60,
        continuation_max_momentum_price=0.60,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    event = _signal_event().model_copy(update={"entry_model": "continuation"})

    submitted = asyncio.run(executor.on_signal(event))

    assert submitted is True
    assert len(client.buy_calls) == 1
    assert client.buy_calls[0]["price"] == 0.60


def test_phase1_follow_taker_partial_retries_one_tick_higher_after_thin_depth(tmp_path) -> None:
    client = _DummyClient()
    client.orderbook = OrderbookSnapshot(
        token_id="yes-1",
        bids=[OrderbookLevel(price=0.53, size=20.0)],
        asks=[OrderbookLevel(price=0.55, size=10.0)],
    )
    client.next_buy_errors = ["no orders found to match with FAK order"]
    client.next_buy_result = {
        "exchange_order_id": "test-order-partial-retry",
        "status": "MATCHED",
        "filled_size": 3.0,
        "average_fill_price": 0.55,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_entry_style="FOLLOW_TAKER_PARTIAL",
        phase1_shares=3.0,
        min_bracket_shares=3.0,
        phase1_max_chase_cents=0.01,
        phase1_follow_taker_retry_attempts=1,
        phase1_follow_taker_retry_delay_seconds=0.0,
        phase1_follow_taker_retry_to_strategy_cap=False,
        entry_range_high=0.64,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    event = _signal_event().model_copy(update={"momentum_price": 0.54, "opposite_price": 0.47})

    submitted = asyncio.run(executor.on_signal(event))

    assert submitted is True
    assert len(client.buy_calls) == 2
    assert client.buy_calls[0]["price"] == 0.54
    assert client.buy_calls[1]["price"] == 0.55


def test_hard_exit_uses_fee_aware_realized_pnl(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-1",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.50,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()
    client.sell_calls.clear()

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.50, no_ask=0.50))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.actual_pnl_usd < -0.85
    assert pos.hard_exit_reason == "STOP_50C"
    assert pos.hard_exit_fill_price == 0.50
    assert client.sell_calls

    asyncio.run(executor.on_window_close(1_700_000_000, "BTC", yes_won=False))
    summary = executor.take_window_summary(1_700_000_000, "BTC")
    assert summary is not None
    assert summary["hard_exited"] is True
    assert summary["hard_exit_reason"] == "STOP_50C"
    assert summary["hard_exit_fill_price"] == 0.50


def test_hard_exit_prefers_bid_side_for_trigger_and_exit_model(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-bid-trigger",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.50,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        hard_exit_trigger_buffer_cents=0.02,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()
    client.sell_calls.clear()

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000.0
    # Live bid stack drives exit pricing — set orderbook so top bid == stop price.
    client.orderbook.bids = [OrderbookLevel(price=0.50, size=20.0)]
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.60, no_ask=0.60, yes_bid=0.51, no_bid=0.51))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert client.sell_calls[0]["price"] == 0.50


def test_hard_exit_tries_stop_price_before_market_through(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-stop-first",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.50,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        hard_exit_trigger_buffer_cents=0.02,
        hard_exit_market_through_cents=0.02,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()
    client.sell_calls.clear()

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    client.orderbook.bids = [OrderbookLevel(price=0.50, size=20.0)]
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.52, no_ask=0.52))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_reason == "STOP_50C"
    assert pos.hard_exit_fill_price == 0.50
    assert [call["price"] for call in client.sell_calls] == [0.50]


def test_hard_exit_retries_lower_if_stop_price_misses(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_sell_results = [
        {
            "exchange_order_id": "test-sell-stop-miss",
            "status": "CANCELLED",
            "filled_size": 0.0,
            "average_fill_price": 0.0,
            "remaining_size": 10.0,
        },
        {
            "exchange_order_id": "test-sell-stop-fallback",
            "status": "MATCHED",
            "filled_size": 10.0,
            "average_fill_price": 0.48,
            "remaining_size": 0.0,
        },
    ]
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        hard_exit_trigger_buffer_cents=0.02,
        hard_exit_market_through_cents=0.02,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()
    client.sell_calls.clear()

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    client.orderbook.bids = [OrderbookLevel(price=0.50, size=20.0), OrderbookLevel(price=0.48, size=20.0)]
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.50, no_ask=0.50))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_fill_price == 0.48
    assert [call["price"] for call in client.sell_calls] == [0.50, 0.48]


def test_hard_exit_stays_at_stop_price_when_market_through_disabled(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_sell_results = [
        {
            "exchange_order_id": "test-sell-stop-miss-1",
            "status": "CANCELLED",
            "filled_size": 0.0,
            "average_fill_price": 0.0,
            "remaining_size": 10.0,
        },
        {
            "exchange_order_id": "test-sell-stop-miss-2",
            "status": "CANCELLED",
            "filled_size": 0.0,
            "average_fill_price": 0.0,
            "remaining_size": 10.0,
        },
    ]
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        hard_exit_trigger_buffer_cents=0.02,
        hard_exit_market_through_cents=0.0,
        hard_exit_fallback_step_cents=0.0,
        hard_exit_retry_cooldown_seconds=2.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    client.orderbook.bids = [OrderbookLevel(price=0.50, size=20.0)]

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)
    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.48, no_ask=0.48))
    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert [call["price"] for call in client.sell_calls] == [0.50]

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_053.0)
    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.47, no_ask=0.47))
    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert [call["price"] for call in client.sell_calls] == [0.50, 0.50]


def test_hard_exit_does_not_run_after_window_close(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 1_050.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.01, no_ask=0.01))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert client.sell_calls == []


def test_hard_exit_retries_on_later_tick_after_unfilled_stop(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_sell_results = [
        {
            "exchange_order_id": "test-sell-stop-miss-1",
            "status": "CANCELLED",
            "filled_size": 0.0,
            "average_fill_price": 0.0,
            "remaining_size": 10.0,
        },
        {
            "exchange_order_id": "test-sell-stop-miss-2",
            "status": "CANCELLED",
            "filled_size": 0.0,
            "average_fill_price": 0.0,
            "remaining_size": 10.0,
        },
        {
            "exchange_order_id": "test-sell-stop-fill",
            "status": "MATCHED",
            "filled_size": 10.0,
            "average_fill_price": 0.48,
            "remaining_size": 0.0,
        },
    ]
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        hard_exit_trigger_buffer_cents=0.02,
        hard_exit_market_through_cents=0.02,
        hard_exit_fallback_step_cents=0.0,
        hard_exit_retry_cooldown_seconds=2.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    # Live bid stack: both [0.50, 0.48] attempted per tick (market_through_cents=0.02)
    client.orderbook.bids = [OrderbookLevel(price=0.50, size=20.0), OrderbookLevel(price=0.48, size=20.0)]

    # Live bid stack drives attempt prices; on full failure last_attempt_ts is
    # reset to 0, so the next tick retries immediately (no cooldown delay).
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)
    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.50, no_ask=0.50))
    # Both [0.50, 0.48] attempted in tick 1 — both CANCELLED. 2 calls total.
    assert len(client.sell_calls) == 2
    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.hard_exit_fill_price == 0.0

    # Tick 2: last_attempt_ts was reset to 0 on failure — retries immediately.
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_051.0)
    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.49, no_ask=0.49))
    # 3rd result (MATCHED at fill_price=0.48) fills at first attempt price (0.50).
    assert len(client.sell_calls) == 3
    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_fill_price == 0.48


def test_hard_exit_steps_down_within_same_tick_when_50c_does_not_fill(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_sell_results = [
        {
            "exchange_order_id": "test-sell-stop-miss-50",
            "status": "CANCELLED",
            "filled_size": 0.0,
            "average_fill_price": 0.0,
            "remaining_size": 10.0,
        },
        {
            "exchange_order_id": "test-sell-stop-fill-48",
            "status": "MATCHED",
            "filled_size": 10.0,
            "average_fill_price": 0.48,
            "remaining_size": 0.0,
        },
    ]
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        hard_exit_market_through_cents=0.0,
        hard_exit_fallback_step_cents=0.02,
        hard_exit_min_sell_price=0.40,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    # fallback_step_cents=0.02: live bid stack provides [0.50, 0.48] for same-tick step-down
    client.orderbook.bids = [OrderbookLevel(price=0.50, size=20.0), OrderbookLevel(price=0.48, size=20.0)]
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.48, no_ask=0.48))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_fill_price == 0.48
    assert [call["price"] for call in client.sell_calls] == [0.50, 0.48]


def test_hard_exit_steps_down_within_same_tick_when_fak_no_match_error_occurs(
    tmp_path, monkeypatch
) -> None:
    client = _DummyClient()
    client.orderbook = OrderbookSnapshot(
        token_id="yes-1",
        bids=[OrderbookLevel(price=0.50, size=20.0), OrderbookLevel(price=0.48, size=20.0)],
        asks=[OrderbookLevel(price=0.58, size=20.0)],
    )
    client.positions = [
        {
            "token_id": "yes-1",
            "quantity": 10.0,
            "avg_price": 0.58,
        }
    ]
    client.next_sell_errors = [
        "PolyApiException[status_code=400, error_message={'error': 'no orders found to match with FAK order. FAK orders are partially filled or killed if no match is found.'}]"
    ]
    client.next_sell_results = [
        {
            "exchange_order_id": "test-sell-stop-fill-48-after-fak-miss",
            "status": "MATCHED",
            "filled_size": 10.0,
            "average_fill_price": 0.48,
            "remaining_size": 0.0,
        }
    ]
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        hard_exit_market_through_cents=0.0,
        hard_exit_fallback_step_cents=0.02,
        hard_exit_min_sell_price=0.40,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.48, no_ask=0.48))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_fill_price == 0.48
    assert [call["price"] for call in client.sell_calls] == [0.50, 0.48]


def test_hard_exit_can_fill_across_visible_depth_fok_chunks(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.orderbook = OrderbookSnapshot(
        token_id="yes-1",
        bids=[
            OrderbookLevel(price=0.50, size=2.0),
            OrderbookLevel(price=0.48, size=3.0),
        ],
        asks=[OrderbookLevel(price=0.58, size=20.0)],
    )
    client.next_sell_results = [
        {
            "exchange_order_id": "test-sell-partial-50",
            "status": "MATCHED",
            "filled_size": 2.0,
            "average_fill_price": 0.50,
            "remaining_size": 0.0,
        },
        {
            "exchange_order_id": "test-sell-partial-48",
            "status": "MATCHED",
            "filled_size": 3.0,
            "average_fill_price": 0.48,
            "remaining_size": 0.0,
        },
    ]
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        hard_exit_market_through_cents=0.0,
        hard_exit_fallback_step_cents=0.02,
        hard_exit_min_sell_price=0.40,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.48, no_ask=0.48))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.p1_shares == 0.0
    assert pos.p1_initial_shares == 5.0
    assert pos.hard_exit_filled_shares == 5.0
    assert round(pos.hard_exit_fill_price, 3) == 0.488
    assert [call["price"] for call in client.sell_calls] == [0.50, 0.48]
    assert all(call["entry_style"] == "FOLLOW_TAKER_PARTIAL" for call in client.sell_calls)
    # Allowance is refreshed once before the attempt loop (not per-price-level)
    assert client.allowance_refresh_calls == ["yes-1"]


def test_hard_exit_treats_tiny_residual_as_dust_and_stops_retrying(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.positions = [
        {
            "token_id": "yes-1",
            "quantity": 10.0,
            "avg_price": 0.58,
        }
    ]
    client.next_sell_result = {
        "exchange_order_id": "test-sell-dust",
        "status": "MATCHED",
        "filled_size": 9.86,
        "average_fill_price": 0.50,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        hard_exit_dust_shares=0.25,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.50, no_ask=0.50))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.p1_shares == 0.0
    assert pos.hard_exit_filled_shares == pytest.approx(9.86)
    assert pos.hard_exit_fill_price == 0.50
    assert len(client.sell_calls) == 1


def test_hard_exit_retries_allowance_failures_then_sells(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.positions = [
        {
            "token_id": "yes-1",
            "quantity": 10.0,
            "avg_price": 0.58,
        }
    ]
    client.next_sell_errors = [
        "Real live order placement failed: PolyApiException[status_code=400, error_message={'error': 'not enough balance / allowance'}]"
    ]
    client.next_sell_result = {
        "exchange_order_id": "test-sell-after-allowance",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.50,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.50, no_ask=0.50))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_fill_price == 0.50
    assert len(client.sell_calls) == 2
    assert client.refresh_live_order_session_calls == 1
    # Allowance refreshed: once before the attempt loop, once on allowance failure
    assert client.allowance_refresh_calls == ["yes-1", "yes-1"]


def test_hard_exit_caps_sell_size_to_visible_position_after_allowance_failure(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.positions = [
        {
            "token_id": "yes-1",
            "quantity": 3.2,
            "avg_price": 0.60,
        }
    ]
    client.next_sell_errors = [
        "Real live order placement failed: PolyApiException[status_code=400, error_message={'error': 'not enough balance / allowance'}]"
    ]
    client.next_sell_result = {
        "exchange_order_id": "test-sell-after-position-reconcile",
        "status": "MATCHED",
        "filled_size": 3.2,
        "average_fill_price": 0.50,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.50, no_ask=0.50))

    assert len(client.sell_calls) == 2
    assert client.sell_calls[0]["size"] == 3.2
    assert client.sell_calls[1]["size"] == 3.2
    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert round(pos.hard_exit_filled_shares, 3) == 3.2
    assert round(pos.p1_shares, 3) == 6.8
    assert round(pos.hard_exit_fill_price, 3) == 0.50


def test_hard_exit_uses_visible_position_when_book_precheck_shows_no_depth(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.orderbook = OrderbookSnapshot(
        token_id="yes-1",
        bids=[],
        asks=[OrderbookLevel(price=0.58, size=20.0)],
    )
    client.positions = [
        {
            "token_id": "yes-1",
            "quantity": 10.0,
            "avg_price": 0.58,
        }
    ]
    client.next_sell_result = {
        "exchange_order_id": "test-sell-blind-visible-position",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.48,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.50, no_ask=0.50, yes_bid=0.52, no_bid=0.52))

    assert len(client.sell_calls) == 1
    assert client.sell_calls[0]["size"] == 10.0
    assert client.sell_calls[0]["entry_style"] == "FOLLOW_TAKER_PARTIAL"
    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_fill_price == 0.48


def test_hard_exit_uses_actual_reported_partial_fill_size(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.orderbook = OrderbookSnapshot(
        token_id="yes-1",
        bids=[OrderbookLevel(price=0.50, size=10.0)],
        asks=[OrderbookLevel(price=0.58, size=20.0)],
    )
    client.next_sell_result = {
        "exchange_order_id": "test-sell-partial-size",
        "status": "MATCHED",
        "filled_size": 2.4,
        "average_fill_price": 0.50,
        "remaining_size": 0.6,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        hard_exit_market_through_cents=0.0,
        hard_exit_fallback_step_cents=0.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000.0
    pos.p1_shares = 3.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.50, no_ask=0.50))

    assert round(pos.hard_exit_filled_shares, 3) == 2.4
    assert round(pos.p1_shares, 3) == 0.6
    assert pos.phase == BracketPhase.PHASE1_FILLED


def test_hard_exit_high_entry_bucket_uses_tighter_stop(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_buy_result = {
        "exchange_order_id": "test-order-high-entry",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.68,
        "remaining_size": 0.0,
    }
    client.next_sell_result = {
        "exchange_order_id": "test-sell-tight-stop",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.54,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        hard_exit_high_entry_price=0.64,
        hard_exit_high_entry_stop_price=0.54,
        hard_exit_trigger_buffer_cents=0.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    event = _signal_event().model_copy(
        update={"entry_model": "continuation", "momentum_price": 0.63}
    )
    asyncio.run(executor.on_signal(event))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    client.orderbook.bids = [OrderbookLevel(price=0.54, size=20.0)]
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_040.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.54, no_ask=0.54))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_reason == "STOP_50C"
    assert client.sell_calls[0]["price"] == 0.54


def test_hard_exit_high_entry_bucket_ignores_continuation_grace(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_buy_result = {
        "exchange_order_id": "test-order-high-entry-grace",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.68,
        "remaining_size": 0.0,
    }
    client.next_sell_result = {
        "exchange_order_id": "test-sell-tight-stop-grace",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.54,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        hard_exit_high_entry_price=0.64,
        hard_exit_high_entry_stop_price=0.54,
        continuation_hard_exit_grace_seconds=30.0,
        continuation_catastrophic_stop_price=0.45,
        hard_exit_trigger_buffer_cents=0.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    event = _signal_event().model_copy(update={"entry_model": "continuation", "momentum_price": 0.63})
    asyncio.run(executor.on_signal(event))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    client.orderbook.bids = [OrderbookLevel(price=0.54, size=20.0)]
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_010.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.54, no_ask=0.54))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_fill_price == 0.54
    assert client.sell_calls[0]["price"] == 0.54


def test_continuation_phase1_retry_ceiling_respects_continuation_cap(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_follow_taker_retry_to_strategy_cap=True,
        entry_range_high=0.68,
        continuation_max_momentum_price=0.66,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    event = _signal_event().model_copy(update={"entry_model": "continuation"})

    assert executor._phase1_retry_ceiling(event, 0.65) == 0.66


def test_hard_exit_ladder_stops_at_controlled_floor(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        hard_exit_stop_price=0.50,
        hard_exit_fallback_step_cents=0.02,
        hard_exit_min_sell_price=0.40,
        hard_exit_emergency_min_sell_price=0.40,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)

    assert executor._build_hard_exit_attempt_prices(0.50, include_emergency=True) == [
        0.50,
        0.48,
        0.46,
        0.44,
        0.42,
        0.40,
    ]


def test_continuation_stop_grace_skips_early_stop_hit(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        continuation_hard_exit_grace_seconds=30.0,
        continuation_catastrophic_stop_price=0.45,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    event = _signal_event().model_copy(update={"entry_model": "continuation"})
    asyncio.run(executor.on_signal(event))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_010.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.50, no_ask=0.50))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.hard_exit_reason == ""
    assert client.sell_calls == []


def test_continuation_catastrophic_stop_still_fires_during_grace(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-2",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.43,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        continuation_hard_exit_grace_seconds=30.0,
        continuation_catastrophic_stop_price=0.45,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    event = _signal_event().model_copy(update={"entry_model": "continuation"})
    asyncio.run(executor.on_signal(event))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_010.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.44, no_ask=0.44))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_reason == "STOP_CATASTROPHIC"
    assert pos.hard_exit_fill_price == 0.43
    assert len(client.sell_calls) == 1


def test_continuation_grace_with_catastrophic_disabled_does_not_force_deep_exit(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        continuation_hard_exit_grace_seconds=30.0,
        continuation_catastrophic_stop_price=0.0,
        hard_exit_market_through_cents=0.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    event = _signal_event().model_copy(update={"entry_model": "continuation"})
    asyncio.run(executor.on_signal(event))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_010.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.44, no_ask=0.44))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.hard_exit_reason == ""
    assert client.sell_calls == []


def test_continuation_stop_fires_normally_after_grace(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-3",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.49,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        continuation_hard_exit_grace_seconds=30.0,
        continuation_catastrophic_stop_price=0.45,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    event = _signal_event().model_copy(update={"entry_model": "continuation"})
    asyncio.run(executor.on_signal(event))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_031.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.50, no_ask=0.50))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_reason == "STOP_50C"
    assert pos.hard_exit_fill_price == 0.49


def test_safe_arm_protection_skips_ordinary_stop_for_lag_entries(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        safe_arm_suspend_stop=True,
        safe_arm_catastrophic_stop_price=0.45,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event().model_copy(update={"entry_model": "lag"})))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    pos.safe_opposite_price = 0.34
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.49, no_ask=0.49))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.hard_exit_reason == ""
    assert client.sell_calls == []


def test_safe_arm_protection_expires_after_safe_breach(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-safe-breach",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.50,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        safe_arm_suspend_stop=True,
        safe_arm_catastrophic_stop_price=0.45,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event().model_copy(update={"entry_model": "lag"})))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    pos.safe_opposite_price = 0.34
    pos.dipped_below_safe_price = True
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.49, no_ask=0.49))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_reason == "STOP_50C"
    assert pos.hard_exit_fill_price == 0.50
    assert len(client.sell_calls) == 1


def test_safe_arm_does_not_suspend_stop_in_default_live_profile(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-safe-arm-default-off",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.50,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        safe_arm_suspend_stop=False,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event().model_copy(update={"entry_model": "lag"})))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    pos.safe_opposite_price = 0.34
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.49, no_ask=0.49))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_reason == "STOP_50C"
    assert pos.hard_exit_fill_price == 0.50
    assert len(client.sell_calls) == 1


def test_phase2_arms_from_dynamic_profitable_ceiling_before_fixed_target(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        min_bracket_shares=1.0,
        phase1_max_chase_cents=0.0,
        phase2_min_locked_profit_per_share=0.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    asyncio.run(executor._check_phase2(pos, yes_ask=0.60, no_ask=0.41))

    expected = max_profitable_opposite_price(0.58, min_net_margin=0.0, category="crypto price")
    assert pos.safe_opposite_price == pytest.approx(expected, abs=1e-4)
    assert pos.safe_opposite_price > 0.41


def test_phase2_tightens_safe_anchor_when_better_target_is_reached(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        min_bracket_shares=1.0,
        phase1_max_chase_cents=0.0,
        phase2_min_locked_profit_per_share=0.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    asyncio.run(executor._check_phase2(pos, yes_ask=0.60, no_ask=0.41))
    assert pos.safe_opposite_price > 0.40

    asyncio.run(executor._check_phase2(pos, yes_ask=0.60, no_ask=0.34))
    assert pos.safe_opposite_price == pytest.approx(0.34)


def test_phase2_virtual_safe_arms_from_peak_when_snapshot_missed(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        min_bracket_shares=1.0,
        phase1_max_chase_cents=0.0,
        phase2_min_locked_profit_per_share=0.0,
        phase2_virtual_arm_from_peak_enabled=True,
        phase2_virtual_arm_buffer_cents=0.02,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.58
    pos.peak_momentum_price = 0.62

    asyncio.run(executor._check_phase2(pos, yes_ask=0.62, no_ask=0.50))

    expected = max_profitable_opposite_price(0.58, min_net_margin=0.0, category="crypto price")
    assert pos.safe_opposite_price == pytest.approx(expected, abs=1e-4)
    assert pos.phase2_tightened is False
    assert client.buy_calls == []


def test_phase2_virtual_ideal_tightens_from_peak_when_snapshot_missed(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        min_bracket_shares=1.0,
        phase1_max_chase_cents=0.0,
        phase2_min_locked_profit_per_share=0.0,
        phase2_virtual_arm_from_peak_enabled=True,
        phase2_virtual_arm_buffer_cents=0.02,
        target_y_price=0.34,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.58
    pos.peak_momentum_price = 0.70

    asyncio.run(executor._check_phase2(pos, yes_ask=0.70, no_ask=0.50))
    asyncio.run(executor._check_phase2(pos, yes_ask=0.68, no_ask=0.49))

    assert pos.safe_opposite_price == pytest.approx(0.34, abs=1e-4)
    assert pos.phase2_tightened is True
    assert pos.dipped_below_safe_price is True
    assert client.buy_calls == []


def test_safe_arm_catastrophic_stop_still_fires_for_lag_entries(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-safe-arm",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.43,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        safe_arm_suspend_stop=True,
        safe_arm_catastrophic_stop_price=0.45,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event().model_copy(update={"entry_model": "lag"})))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000
    pos.safe_opposite_price = 0.34
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.44, no_ask=0.44))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_reason == "STOP_CATASTROPHIC"
    assert pos.hard_exit_fill_price == 0.43
    assert len(client.sell_calls) == 1


def test_safe_arm_still_allows_final_window_loss_exit(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-final-window",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.53,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        hard_exit_final_seconds=30.0,
        safe_arm_suspend_stop=True,
        safe_arm_catastrophic_stop_price=0.45,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event().model_copy(update={"entry_model": "lag"})))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 1_070.0
    pos.safe_opposite_price = 0.34
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_045.0)

    asyncio.run(executor._check_hard_exit(pos, yes_ask=0.55, no_ask=0.55))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_reason == "FINAL_30S_LOSS"
    assert pos.hard_exit_fill_price == 0.53


# ---------------------------------------------------------------------------
# Layer 1: Shallow reversal sell — fill confirmation contract
# ---------------------------------------------------------------------------


def test_shallow_reversal_sell_full_fill_closes_position(tmp_path, monkeypatch) -> None:
    """
    A confirmed fill from _check_shallow_reversal_sell should mark the position
    HARD_EXITED with the confirmed average_fill_price (not just the attempt price),
    zero pos.p1_shares to prevent on_window_close double-counting, and set a
    fee-aware actual_pnl_usd.
    """
    client = _DummyClient()
    # Sell result: exchange confirms full fill at 0.56
    client.next_sell_result = {
        "exchange_order_id": "test-sell-shallow",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.56,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        shallow_reversal_drop_threshold=0.02,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    # Simulate post-fill state: Phase 2 armed (safe_opposite_price set) but NOT
    # tightened. Peak was 0.60, price dropped 0.03 → reversal triggered.
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_fill_price = 0.58
    pos.peak_momentum_price = 0.60
    pos.safe_opposite_price = 0.38   # Phase 2 was armed
    pos.phase2_tightened = False     # but never tightened — shallow reversal fires
    pos.window_close_ts = 2_000.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    # Price is 0.57 (below 0.60 - 0.02 = 0.58 threshold) → reversal fires
    asyncio.run(executor._check_shallow_reversal_sell(
        pos, yes_ask=0.57, no_ask=0.43, yes_bid=0.56, no_bid=0.44
    ))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_reason == "SHALLOW_REVERSAL_SELL"
    # Confirmed fill price from average_fill_price, not just attempt_price
    assert pos.hard_exit_fill_price == 0.56
    assert pos.hard_exit_filled_shares == 10.0
    # p1_shares zeroed to prevent on_window_close double-counting
    assert pos.p1_shares == 0.0
    # Fee-aware PnL: entry cost > exit proceeds → small loss (sold at entry)
    assert pos.actual_pnl_usd is not None
    assert pos.closed_at is not None


def test_shallow_reversal_sell_no_fill_leaves_hard_exit_backstop(tmp_path, monkeypatch) -> None:
    """
    If _confirm_follow_taker_fill returns filled=False for all attempts, the
    position must NOT be marked HARD_EXITED — the hard exit remains as backstop.
    """
    client = _DummyClient()
    # Sell result: exchange returns a CANCELLED / no fill
    client.next_sell_result = {
        "exchange_order_id": "test-sell-shallow-miss",
        "status": "CANCELLED",
        "filled_size": 0.0,
        "average_fill_price": 0.0,
        "remaining_size": 10.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        shallow_reversal_drop_threshold=0.02,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_fill_price = 0.58
    pos.peak_momentum_price = 0.60
    pos.safe_opposite_price = 0.38   # Phase 2 armed
    pos.phase2_tightened = False
    pos.window_close_ts = 2_000.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_shallow_reversal_sell(
        pos, yes_ask=0.57, no_ask=0.43, yes_bid=0.56, no_bid=0.44
    ))

    # Position stays PHASE1_FILLED — hard exit is still the backstop
    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.hard_exit_reason == ""
    # p1_shares still intact so hard exit can execute
    assert pos.p1_shares == 10.0


# ---------------------------------------------------------------------------
# Layer 0.5: Runner profit-lock — strong unarmed winner gives back from peak
# ---------------------------------------------------------------------------


def test_runner_profit_lock_full_fill_closes_position(tmp_path, monkeypatch) -> None:
    """
    A strong favourable move that never armed Phase 2 should be sold on a
    meaningful giveback once the token is sell-ready.
    """
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-runner-lock",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.63,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        runner_profit_lock_enabled=True,
        runner_profit_lock_min_favorable_cents=0.08,
        runner_profit_lock_giveback_cents=0.04,
        hard_exit_stop_price=0.50,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_fill_price = 0.58
    pos.peak_momentum_price = 0.68
    pos.safe_opposite_price = 0.0
    pos.window_close_ts = 2_000.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_runner_profit_lock(
        pos, yes_ask=0.52, no_ask=0.48, yes_bid=0.51, no_bid=0.49
    ))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_reason == "RUNNER_PROFIT_LOCK"
    assert pos.hard_exit_fill_price == pytest.approx(0.63, abs=1e-4)
    assert pos.hard_exit_filled_shares == pytest.approx(10.0, abs=1e-5)
    assert pos.p1_shares == 0.0
    assert pos.actual_pnl_usd is not None


def test_runner_profit_lock_suppressed_until_sell_ready(tmp_path, monkeypatch) -> None:
    """
    The runner lock must not bypass the Polygon settlement constraint.
    """
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        runner_profit_lock_enabled=True,
        runner_profit_lock_min_favorable_cents=0.08,
        runner_profit_lock_giveback_cents=0.04,
        hard_exit_stop_price=0.50,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()
    client.sell_calls.clear()

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = False
    pos.p1_fill_price = 0.58
    pos.peak_momentum_price = 0.68
    pos.safe_opposite_price = 0.0
    pos.window_close_ts = 2_000.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_runner_profit_lock(
        pos, yes_ask=0.64, no_ask=0.36, yes_bid=0.63, no_bid=0.37
    ))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.hard_exit_reason == ""
    assert pos.p1_shares == 10.0
    assert client.sell_calls == []


def test_runner_profit_lock_skips_when_phase2_already_armed(tmp_path, monkeypatch) -> None:
    """
    Once safe_y is armed, the normal shallow-reversal / Phase 2 logic should own
    the position; runner profit-lock must stay out of the way.
    """
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        runner_profit_lock_enabled=True,
        runner_profit_lock_min_favorable_cents=0.08,
        runner_profit_lock_giveback_cents=0.04,
        hard_exit_stop_price=0.50,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()
    client.sell_calls.clear()

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_fill_price = 0.58
    pos.peak_momentum_price = 0.68
    pos.safe_opposite_price = 0.38
    pos.window_close_ts = 2_000.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_runner_profit_lock(
        pos, yes_ask=0.64, no_ask=0.36, yes_bid=0.63, no_bid=0.37
    ))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.hard_exit_reason == ""
    assert pos.p1_shares == 10.0
    assert client.sell_calls == []


def test_runner_profit_lock_holds_proven_runner_above_floor(tmp_path, monkeypatch) -> None:
    """
    A strong unarmed runner should not be sold immediately on giveback while it
    is still above the pre-arm danger floor.
    """
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        runner_profit_lock_enabled=True,
        runner_profit_lock_min_favorable_cents=0.08,
        runner_profit_lock_giveback_cents=0.04,
        hard_exit_stop_price=0.45,
        crossback_stop_buffer=0.08,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_fill_price = 0.55
    pos.peak_momentum_price = 0.70
    pos.safe_opposite_price = 0.0
    pos.window_close_ts = 2_000.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_runner_profit_lock(
        pos, yes_ask=0.50, no_ask=0.51, yes_bid=0.50, no_bid=0.51
    ))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.hard_exit_reason == ""
    assert pos.p1_shares == 10.0
    assert client.sell_calls == []


def test_proven_runner_hard_exit_defers_then_fires_after_confirm(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_buy_result = {
        "exchange_order_id": "test-buy-proven-runner",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.55,
        "remaining_size": 0.0,
    }
    client.next_sell_result = {
        "exchange_order_id": "test-sell-proven-runner",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.46,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.45,
        crossback_stop_buffer=0.08,
        proven_runner_hard_exit_enabled=True,
        proven_runner_hard_exit_confirm_seconds=8.0,
        proven_runner_hard_exit_catastrophic_stop=0.40,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_fill_price = 0.55
    pos.peak_momentum_price = 0.75
    pos.window_close_ts = 2_000.0

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_000.0)
    asyncio.run(executor._check_hard_exit(
        pos, yes_ask=0.44, no_ask=0.56, yes_bid=0.46, no_bid=0.54
    ))
    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert client.sell_calls == []
    assert pos.proven_runner_hard_exit_breach_at == pytest.approx(1_000.0)

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_005.0)
    asyncio.run(executor._check_hard_exit(
        pos, yes_ask=0.44, no_ask=0.56, yes_bid=0.46, no_bid=0.54
    ))
    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert client.sell_calls == []

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_009.0)
    asyncio.run(executor._check_hard_exit(
        pos, yes_ask=0.44, no_ask=0.56, yes_bid=0.46, no_bid=0.54
    ))
    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_reason == "STOP_50C"
    assert pos.hard_exit_fill_price == 0.46
    assert len(client.sell_calls) == 1


def test_proven_runner_hard_exit_resets_when_price_recovers(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_buy_result = {
        "exchange_order_id": "test-buy-proven-runner-reset",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.55,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.45,
        crossback_stop_buffer=0.08,
        proven_runner_hard_exit_enabled=True,
        proven_runner_hard_exit_confirm_seconds=8.0,
        proven_runner_hard_exit_catastrophic_stop=0.40,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_fill_price = 0.55
    pos.peak_momentum_price = 0.75
    pos.window_close_ts = 2_000.0

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_000.0)
    asyncio.run(executor._check_hard_exit(
        pos, yes_ask=0.44, no_ask=0.56, yes_bid=0.46, no_bid=0.54
    ))
    assert pos.proven_runner_hard_exit_breach_at == pytest.approx(1_000.0)

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_004.0)
    asyncio.run(executor._check_hard_exit(
        pos, yes_ask=0.52, no_ask=0.48, yes_bid=0.52, no_bid=0.48
    ))
    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.proven_runner_hard_exit_breach_at == pytest.approx(0.0)
    assert client.sell_calls == []

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_009.0)
    asyncio.run(executor._check_hard_exit(
        pos, yes_ask=0.44, no_ask=0.56, yes_bid=0.46, no_bid=0.54
    ))
    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.proven_runner_hard_exit_breach_at == pytest.approx(1_009.0)
    assert client.sell_calls == []


def test_proven_runner_hard_exit_catastrophic_break_exits_immediately(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_buy_result = {
        "exchange_order_id": "test-buy-proven-runner-cat",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.55,
        "remaining_size": 0.0,
    }
    client.next_sell_result = {
        "exchange_order_id": "test-sell-proven-runner-cat",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.39,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.45,
        crossback_stop_buffer=0.08,
        proven_runner_hard_exit_enabled=True,
        proven_runner_hard_exit_confirm_seconds=8.0,
        proven_runner_hard_exit_catastrophic_stop=0.40,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_fill_price = 0.55
    pos.peak_momentum_price = 0.75
    pos.window_close_ts = 2_000.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_000.0)

    asyncio.run(executor._check_hard_exit(
        pos, yes_ask=0.39, no_ask=0.61, yes_bid=0.39, no_bid=0.61
    ))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_reason == "STOP_50C"
    assert pos.hard_exit_fill_price == 0.39
    assert pos.proven_runner_hard_exit_breach_at == pytest.approx(0.0)
    assert len(client.sell_calls) == 1


# ---------------------------------------------------------------------------
# Layer 3: Crossback stop — fill confirmation contract
# ---------------------------------------------------------------------------


def test_crossback_stop_full_fill_closes_position(tmp_path, monkeypatch) -> None:
    """
    A confirmed fill from _check_crossback_stop should mark the position
    HARD_EXITED, zero p1_shares, set a fee-aware actual_pnl_usd, and record
    the confirmed fill price — not the attempt price.
    """
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-crossback",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.54,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        crossback_stop_buffer=0.05,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    # Never-armed (Phase 2 was never armed): safe_opposite_price == 0
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_fill_price = 0.58
    pos.safe_opposite_price = 0.0
    pos.window_close_ts = 2_000.0
    # Time = 1_010 so seconds_since_fill = 10 > 3s grace
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_010.0)

    # Price dropped to 0.52 (below 0.58 - 0.05 = 0.53 threshold)
    asyncio.run(executor._check_crossback_stop(
        pos, yes_ask=0.52, no_ask=0.48, yes_bid=0.51, no_bid=0.49
    ))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_reason == "CROSSBACK_STOP"
    assert pos.hard_exit_fill_price == 0.54
    assert pos.hard_exit_filled_shares == 10.0
    assert pos.p1_shares == 0.0
    assert pos.actual_pnl_usd is not None
    assert pos.closed_at is not None


def test_crossback_stop_no_fill_leaves_hard_exit_backstop(tmp_path, monkeypatch) -> None:
    """
    If _confirm_follow_taker_fill returns filled=False for all crossback-stop
    attempts, the position must stay PHASE1_FILLED so the hard exit remains as
    the true backstop.
    """
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-crossback-miss",
        "status": "CANCELLED",
        "filled_size": 0.0,
        "average_fill_price": 0.0,
        "remaining_size": 10.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        crossback_stop_buffer=0.05,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_fill_price = 0.58
    pos.safe_opposite_price = 0.0
    pos.window_close_ts = 2_000.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_010.0)

    asyncio.run(executor._check_crossback_stop(
        pos, yes_ask=0.52, no_ask=0.48, yes_bid=0.51, no_bid=0.49
    ))

    # Position stays PHASE1_FILLED — hard exit is still the backstop
    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.hard_exit_reason == ""
    assert pos.p1_shares == 10.0


# ---------------------------------------------------------------------------
# Layer 1/3: Partial-fill residual handling
# ---------------------------------------------------------------------------


def test_shallow_reversal_partial_fill_reduces_p1_shares_for_hard_exit(tmp_path, monkeypatch) -> None:
    """
    When the exchange confirms a partial fill (filled_size < p1_shares, residual
    > dust), the position must NOT be marked HARD_EXITED.  p1_shares must be
    reduced to the unfilled residual so that the hard exit can sell the remainder.
    The PnL and hard_exit_filled_shares must reflect only the confirmed shares.
    """
    client = _DummyClient()
    # Exchange confirms only 4 out of 10 shares filled
    client.next_sell_result = {
        "exchange_order_id": "test-sell-partial",
        "status": "MATCHED",
        "filled_size": 4.0,
        "average_fill_price": 0.57,
        "remaining_size": 6.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        hard_exit_dust_shares=0.5,
        shallow_reversal_drop_threshold=0.02,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_fill_price = 0.58
    pos.peak_momentum_price = 0.60
    pos.safe_opposite_price = 0.38
    pos.phase2_tightened = False
    pos.window_close_ts = 2_000.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_shallow_reversal_sell(
        pos, yes_ask=0.57, no_ask=0.43, yes_bid=0.56, no_bid=0.44
    ))

    # Partial fill — position stays PHASE1_FILLED so hard exit handles residual
    assert pos.phase == BracketPhase.PHASE1_FILLED
    # p1_shares reduced to unfilled residual
    assert pos.p1_shares == pytest.approx(6.0, abs=1e-5)
    # Already-filled portion is tracked
    assert pos.hard_exit_filled_shares == pytest.approx(4.0, abs=1e-5)
    assert pos.hard_exit_fill_price == pytest.approx(0.57, abs=1e-4)
    # PnL reflects only the 4 filled shares
    assert pos.actual_pnl_usd is not None
    # hard_exit_reason set so Layer 1 cannot fire again and overwrite accounting
    assert pos.early_exit_partial_reason == "SHALLOW_REVERSAL_PARTIAL"


def test_crossback_stop_partial_fill_reduces_p1_shares_for_hard_exit(tmp_path, monkeypatch) -> None:
    """
    Same partial-residual contract for Layer 3: partial fill must leave
    pos.phase == PHASE1_FILLED and p1_shares at the unfilled residual.
    """
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-cb-partial",
        "status": "MATCHED",
        "filled_size": 3.0,
        "average_fill_price": 0.54,
        "remaining_size": 7.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        hard_exit_dust_shares=0.5,
        crossback_stop_buffer=0.05,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_fill_price = 0.58
    pos.safe_opposite_price = 0.0
    pos.window_close_ts = 2_000.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_010.0)

    asyncio.run(executor._check_crossback_stop(
        pos, yes_ask=0.52, no_ask=0.48, yes_bid=0.51, no_bid=0.49
    ))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.p1_shares == pytest.approx(7.0, abs=1e-5)
    assert pos.hard_exit_filled_shares == pytest.approx(3.0, abs=1e-5)
    assert pos.actual_pnl_usd is not None
    # hard_exit_reason set so Layer 3 cannot fire again and overwrite accounting
    assert pos.early_exit_partial_reason == "CROSSBACK_PARTIAL"


# ---------------------------------------------------------------------------
# Layer 1/3: Allowance failure does not abort the sell attempt
# ---------------------------------------------------------------------------


def test_shallow_reversal_allowance_failure_still_attempts_sell(tmp_path, monkeypatch) -> None:
    """
    If ensure_token_sell_allowance raises, Layer 1 must warn and proceed with the
    sell attempt rather than aborting.  A confirmed fill after allowance failure
    must still close the position correctly.
    """
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-after-allowance-fail",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.56,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        shallow_reversal_drop_threshold=0.02,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_fill_price = 0.58
    pos.peak_momentum_price = 0.60
    pos.safe_opposite_price = 0.38
    pos.phase2_tightened = False
    pos.window_close_ts = 2_000.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    # Install the failing allowance AFTER on_signal (Phase 1 readiness also calls it)
    allowance_calls: list[str] = []

    async def failing_allowance(token_id: str) -> dict:
        allowance_calls.append(token_id)
        raise RuntimeError("allowance service unavailable")

    client.ensure_token_sell_allowance = failing_allowance  # type: ignore[method-assign]

    asyncio.run(executor._check_shallow_reversal_sell(
        pos, yes_ask=0.57, no_ask=0.43, yes_bid=0.56, no_bid=0.44
    ))

    # Allowance was attempted (and raised)
    assert allowance_calls == ["yes-1"]
    # Despite allowance failure, sell was still attempted and fill confirmed
    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_reason == "SHALLOW_REVERSAL_SELL"
    assert pos.p1_shares == 0.0


def test_crossback_stop_allowance_failure_still_attempts_sell(tmp_path, monkeypatch) -> None:
    """
    Same allowance-failure resilience contract for Layer 3.
    """
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-cb-after-allowance-fail",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.54,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        crossback_stop_buffer=0.05,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_fill_price = 0.58
    pos.safe_opposite_price = 0.0
    pos.window_close_ts = 2_000.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_010.0)

    # Install the failing allowance AFTER on_signal (Phase 1 readiness also calls it)
    allowance_calls: list[str] = []

    async def failing_allowance(token_id: str) -> dict:
        allowance_calls.append(token_id)
        raise RuntimeError("allowance service unavailable")

    client.ensure_token_sell_allowance = failing_allowance  # type: ignore[method-assign]

    asyncio.run(executor._check_crossback_stop(
        pos, yes_ask=0.52, no_ask=0.48, yes_bid=0.51, no_bid=0.49
    ))

    assert allowance_calls == ["yes-1"]
    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_reason == "CROSSBACK_STOP"
    assert pos.p1_shares == 0.0


# ---------------------------------------------------------------------------
# Layer 1/3: Second-tick firing blocked after partial fill (overwrite regression)
# ---------------------------------------------------------------------------


def test_shallow_reversal_second_tick_blocked_after_partial_fill(tmp_path, monkeypatch) -> None:
    """
    Regression: after a partial Layer 1 fill, hard_exit_reason is set to
    "SHALLOW_REVERSAL_PARTIAL".  A second call to _check_shallow_reversal_sell
    on the next tick must be a no-op — the accounting fields written by the first
    partial fill must not be overwritten.
    """
    client = _DummyClient()
    # First call: partial fill — 4 of 10 shares
    client.next_sell_results = [
        {
            "exchange_order_id": "test-sell-partial-1",
            "status": "MATCHED",
            "filled_size": 4.0,
            "average_fill_price": 0.57,
            "remaining_size": 6.0,
        },
        # This result should never be consumed — the second call must be blocked
        {
            "exchange_order_id": "test-sell-partial-2",
            "status": "MATCHED",
            "filled_size": 3.0,
            "average_fill_price": 0.56,
            "remaining_size": 3.0,
        },
    ]
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        hard_exit_dust_shares=0.5,
        shallow_reversal_drop_threshold=0.02,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_fill_price = 0.58
    pos.peak_momentum_price = 0.60
    pos.safe_opposite_price = 0.38
    pos.phase2_tightened = False
    pos.window_close_ts = 2_000.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    # First tick: partial fill
    asyncio.run(executor._check_shallow_reversal_sell(
        pos, yes_ask=0.57, no_ask=0.43, yes_bid=0.56, no_bid=0.44
    ))
    assert pos.early_exit_partial_reason == "SHALLOW_REVERSAL_PARTIAL"
    assert pos.hard_exit_filled_shares == pytest.approx(4.0, abs=1e-5)
    assert pos.p1_shares == pytest.approx(6.0, abs=1e-5)
    first_pnl = pos.actual_pnl_usd

    # Second tick: must be a complete no-op (guard fires on hard_exit_reason)
    asyncio.run(executor._check_shallow_reversal_sell(
        pos, yes_ask=0.56, no_ask=0.44, yes_bid=0.55, no_bid=0.45
    ))

    # Accounting fields must be unchanged from after the first partial
    assert pos.hard_exit_filled_shares == pytest.approx(4.0, abs=1e-5)
    assert pos.p1_shares == pytest.approx(6.0, abs=1e-5)
    assert pos.actual_pnl_usd == pytest.approx(first_pnl, abs=1e-6)
    # The second sell result was never consumed
    assert len(client.next_sell_results) == 1


def test_crossback_stop_second_tick_blocked_after_partial_fill(tmp_path, monkeypatch) -> None:
    """
    Same regression guard for Layer 3: partial fill sets hard_exit_reason to
    "CROSSBACK_PARTIAL", blocking any subsequent tick from overwriting state.
    """
    client = _DummyClient()
    client.next_sell_results = [
        {
            "exchange_order_id": "test-sell-cb-partial-1",
            "status": "MATCHED",
            "filled_size": 3.0,
            "average_fill_price": 0.54,
            "remaining_size": 7.0,
        },
        # Should never be consumed
        {
            "exchange_order_id": "test-sell-cb-partial-2",
            "status": "MATCHED",
            "filled_size": 2.0,
            "average_fill_price": 0.53,
            "remaining_size": 5.0,
        },
    ]
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        hard_exit_dust_shares=0.5,
        crossback_stop_buffer=0.05,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_fill_price = 0.58
    pos.safe_opposite_price = 0.0
    pos.window_close_ts = 2_000.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_010.0)

    # First tick: partial fill
    asyncio.run(executor._check_crossback_stop(
        pos, yes_ask=0.52, no_ask=0.48, yes_bid=0.51, no_bid=0.49
    ))
    assert pos.early_exit_partial_reason == "CROSSBACK_PARTIAL"
    assert pos.hard_exit_filled_shares == pytest.approx(3.0, abs=1e-5)
    assert pos.p1_shares == pytest.approx(7.0, abs=1e-5)
    first_pnl = pos.actual_pnl_usd

    # Second tick: must be blocked
    asyncio.run(executor._check_crossback_stop(
        pos, yes_ask=0.51, no_ask=0.49, yes_bid=0.50, no_bid=0.50
    ))

    assert pos.hard_exit_filled_shares == pytest.approx(3.0, abs=1e-5)
    assert pos.p1_shares == pytest.approx(7.0, abs=1e-5)
    assert pos.actual_pnl_usd == pytest.approx(first_pnl, abs=1e-6)
    assert len(client.next_sell_results) == 1


# ---------------------------------------------------------------------------
# Phase 2 resting limit — full lifecycle
# ---------------------------------------------------------------------------


def _resting_cfg(tmp_path) -> CryptoDirectionConfig:
    """Base config with resting limit enabled and all required fields."""
    return CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        phase2_enabled=True,
        phase2_reversal_threshold=0.01,
        phase2_min_locked_profit_per_share=0.0,
        phase2_resting_limit_enabled=True,
        hard_exit_stop_price=0.50,
        hard_exit_final_seconds=30.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )


def test_phase2_resting_posts_gtc_on_breach(tmp_path) -> None:
    """
    When phase2_resting_limit_enabled=True, the first time the opposite-side
    price breaches safe_y by reversal_threshold, a GTC buy order must be posted
    at safe_y and the position must transition to PHASE2_PENDING.
    """
    client = _DummyClient()
    executor = BracketExecutor(_resting_cfg(tmp_path), client)
    # Phase 1 uses the default next_buy_result (MATCHED)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.58
    pos.p2_token_id = "no-1"

    # ARM: no_ask drops to safe_y territory
    asyncio.run(executor._check_phase2(pos, yes_ask=0.60, no_ask=0.41))
    assert pos.safe_opposite_price > 0   # armed

    # TIGHTEN: drops to target_y zone (must be <= target_y_price=0.34)
    asyncio.run(executor._check_phase2(pos, yes_ask=0.60, no_ask=0.33))
    assert pos.phase2_tightened is True   # safe_y now tightened to 0.33

    # Override next_buy_result for the GTC post (Phase 1 already consumed the default)
    client.next_buy_result = {
        "exchange_order_id": "test-p2-resting-1",
        "status": "LIVE",
        "filled_size": 0.0,
        "average_fill_price": 0.0,
        "remaining_size": 10.0,
    }

    # BREACH: drops past tightened safe_y - reversal_threshold (0.33 - 0.01 = 0.32)
    asyncio.run(executor._check_phase2(pos, yes_ask=0.60, no_ask=0.31))

    assert pos.phase == BracketPhase.PHASE2_PENDING
    assert pos.p2_resting_order_id == "test-p2-resting-1"
    assert pos.p2_order_id == "test-p2-resting-1"
    assert pos.p2_price == pytest.approx(pos.safe_opposite_price, abs=1e-4)
    # Confirm the order was posted as a GTC buy
    gtc_calls = [c for c in client.buy_calls if c.get("entry_style") == "GTC"]
    assert len(gtc_calls) == 1
    assert gtc_calls[0]["token_id"] == "no-1"


def test_phase2_resting_fill_completes_bracket(tmp_path, monkeypatch) -> None:
    """
    When _poll_phase2_resting_order finds the GTC order is MATCHED/FILLED,
    the position must transition to BRACKET_COMPLETE with correct fill price
    and locked PnL.
    """
    client = _DummyClient()
    executor = BracketExecutor(_resting_cfg(tmp_path), client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.58
    pos.p2_token_id = "no-1"
    pos.p2_shares = 10.0
    pos.p2_price = 0.35
    pos.p2_resting_order_id = "test-p2-resting-fill"
    pos.p2_order_id = "test-p2-resting-fill"
    pos.phase = BracketPhase.PHASE2_PENDING

    # Exchange reports the resting order filled
    client.next_buy_result = {
        "exchange_order_id": "test-p2-resting-fill",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.35,
        "remaining_size": 0.0,
    }
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._poll_phase2_resting_order(pos))

    assert pos.phase == BracketPhase.BRACKET_COMPLETE
    assert pos.p2_fill_price == pytest.approx(0.35, abs=1e-4)
    assert pos.p2_resting_order_id == ""
    # PnL is intentionally 0.0 here — on_window_close() is the sole PnL
    # authority (prevents double-counting).  The guaranteed margin is logged
    # and audited; actual_pnl_usd is finalized at settlement only.
    assert pos.actual_pnl_usd == pytest.approx(0.0, abs=1e-6)


def test_phase2_resting_cancelled_falls_back_to_phase1_filled(tmp_path) -> None:
    """
    If the GTC resting order is CANCELLED on the exchange (e.g. market admin
    cancel), _poll_phase2_resting_order must fall back to PHASE1_FILLED so
    hard exit can act as backstop.
    """
    client = _DummyClient()
    executor = BracketExecutor(_resting_cfg(tmp_path), client)
    asyncio.run(executor.on_signal(_signal_event()))
    # Override get_order_status to return CANCELLED for the resting order
    client.next_buy_result = {
        "exchange_order_id": "test-p2-resting-cancel",
        "status": "CANCELLED",
        "filled_size": 0.0,
        "average_fill_price": 0.0,
        "remaining_size": 10.0,
    }

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.58
    pos.p2_shares = 10.0
    pos.p2_price = 0.35
    pos.p2_resting_order_id = "test-p2-resting-cancel"
    pos.p2_order_id = "test-p2-resting-cancel"
    pos.phase = BracketPhase.PHASE2_PENDING

    asyncio.run(executor._poll_phase2_resting_order(pos))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.p2_resting_order_id == ""
    assert pos.p2_order_id == ""


def test_phase2_resting_hard_exit_cancels_p2_then_sells_p1(tmp_path, monkeypatch) -> None:
    """
    When phase is PHASE2_PENDING and the hard exit stop is hit, _check_hard_exit
    must cancel the resting P2 order, restore PHASE1_FILLED, then execute the
    Phase 1 sell.  The cancelled order ID must appear in client.cancelled_order_ids.
    """
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-hard-exit-p2",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.50,
        "remaining_size": 0.0,
    }
    executor = BracketExecutor(_resting_cfg(tmp_path), client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_fill_price = 0.58
    pos.p2_resting_order_id = "test-p2-resting-to-cancel"
    pos.p2_order_id = "test-p2-resting-to-cancel"
    pos.p2_shares = 10.0
    pos.p2_price = 0.35
    pos.window_close_ts = 2_000.0
    pos.phase = BracketPhase.PHASE2_PENDING
    # Simulate clean cancel (no partial fill) returned by get_order_status
    # after _cancel_resting_p2_and_reconcile sends the cancel request.
    client.next_buy_result = {
        "exchange_order_id": "test-p2-resting-to-cancel",
        "status": "CANCELLED",
        "filled_size": 0.0,
        "average_fill_price": 0.0,
        "remaining_size": 10.0,
    }
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    # Mark price at 0.50 — triggers hard exit stop
    asyncio.run(executor._check_hard_exit(
        pos, yes_ask=0.50, no_ask=0.50, yes_bid=0.50, no_bid=0.50
    ))

    # Resting order was cancelled before the Phase 1 sell
    assert "test-p2-resting-to-cancel" in client.cancelled_order_ids
    assert pos.p2_resting_order_id == ""
    # Phase 1 was sold and position is hard-exited
    assert pos.phase == BracketPhase.HARD_EXITED
    assert client.sell_calls


def test_phase2_resting_window_close_cancels_order_and_settles_phase1(tmp_path) -> None:
    """
    on_window_close with PHASE2_PENDING must cancel the resting GTC order and
    settle the position as Phase1-only, exactly as it does for FOK-pending orders.
    """
    client = _DummyClient()
    executor = BracketExecutor(_resting_cfg(tmp_path), client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.58
    pos.p2_resting_order_id = "test-p2-resting-wc"
    pos.p2_order_id = "test-p2-resting-wc"
    pos.p2_shares = 10.0
    pos.p2_price = 0.35
    pos.phase = BracketPhase.PHASE2_PENDING
    # Simulate clean cancel returned by get_order_status inside the reconcile helper.
    client.next_buy_result = {
        "exchange_order_id": "test-p2-resting-wc",
        "status": "CANCELLED",
        "filled_size": 0.0,
        "average_fill_price": 0.0,
        "remaining_size": 10.0,
    }

    asyncio.run(executor.on_window_close(1_700_000_000, "BTC", yes_won=True))

    # Resting order was cancelled
    assert "test-p2-resting-wc" in client.cancelled_order_ids
    # Summary stored, position settled as Phase1-only
    summary = executor.take_window_summary(1_700_000_000, "BTC")
    assert summary is not None
    assert summary["phase2_filled"] is False
    assert summary["hard_exited"] is False


# ---------------------------------------------------------------------------
# Entry filter — _check_entry_filter + on_signal integration
# ---------------------------------------------------------------------------

def _filter_cfg(tmp_path, **overrides) -> CryptoDirectionConfig:
    """Config with entry_filter_enabled=True and all filter rules active."""
    defaults = dict(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        entry_filter_enabled=True,
        entry_filter_skip_lag_model=True,
        entry_filter_max_gap_to_ceiling=0.025,
        entry_filter_min_minutes_remaining=7.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    defaults.update(overrides)
    return CryptoDirectionConfig(**defaults)


def _continuation_signal(**overrides) -> BracketSignalEvent:
    """A passing continuation signal (all filter rules satisfied by default)."""
    base = _signal_event()
    # Override entry_model and minutes_remaining to values that pass all rules.
    # entry_model is not a constructor arg on the default helper, so patch it.
    sig = base.model_copy(update={"entry_model": "continuation", "minutes_remaining": 12.0})
    if overrides:
        sig = sig.model_copy(update=overrides)
    return sig


def test_entry_filter_disabled_passes_lag_signal(tmp_path) -> None:
    """When entry_filter_enabled=False, lag signals are NOT skipped."""
    client = _DummyClient()
    cfg = _filter_cfg(tmp_path, entry_filter_enabled=False)
    executor = BracketExecutor(cfg, client)

    lag_signal = _signal_event()  # default entry_model="lag"
    result = asyncio.run(executor.on_signal(lag_signal))

    # Filter is off → Phase 1 should be submitted
    assert result is True
    assert len(client.buy_calls) == 1


def test_entry_filter_shadow_logs_reason_while_filter_is_disabled(tmp_path) -> None:
    client = _DummyClient()
    cfg = _filter_cfg(
        tmp_path,
        entry_filter_enabled=False,
        entry_filter_shadow_logging_enabled=True,
    )
    executor = BracketExecutor(cfg, client)

    lag_signal = _signal_event()
    result = asyncio.run(executor.on_signal(lag_signal))

    assert result is True
    assert len(client.buy_calls) == 1
    audit_log = tmp_path / "bracket_trades.jsonl"
    entries = [json.loads(l) for l in audit_log.read_text().splitlines() if l]
    shadow = [e for e in entries if e.get("type") == "SIGNAL_FILTER_SHADOW"]
    assert len(shadow) == 1
    assert shadow[0]["would_skip"] is True
    assert "LAG_MODEL" in shadow[0]["reason"]
    assert shadow[0]["filter_enabled"] is False


def test_entry_filter_skips_lag_model(tmp_path) -> None:
    """entry_filter_skip_lag_model=True must skip entry_model='lag' signals."""
    client = _DummyClient()
    executor = BracketExecutor(_filter_cfg(tmp_path), client)

    lag_signal = _signal_event()  # default entry_model="lag"
    result = asyncio.run(executor.on_signal(lag_signal))

    assert result is False
    assert len(client.buy_calls) == 0
    # Audit event written
    audit_log = tmp_path / "bracket_trades.jsonl"
    entries = [json.loads(l) for l in audit_log.read_text().splitlines() if l]
    filtered = [e for e in entries if e.get("type") == "SIGNAL_FILTERED"]
    assert len(filtered) == 1
    assert "LAG_MODEL" in filtered[0]["reason"]


def test_entry_filter_skips_large_gap(tmp_path) -> None:
    """Opposite-side price too far above profitable ceiling must be skipped."""
    client = _DummyClient()
    executor = BracketExecutor(_filter_cfg(tmp_path), client)

    # momentum_price=0.58 → profitable_ceiling ≈ 0.4125
    # opposite_price=0.46 → gap = 0.46 - 0.4125 = 0.0475 > 0.025 → skip
    big_gap_signal = _continuation_signal(opposite_price=0.46)
    result = asyncio.run(executor.on_signal(big_gap_signal))

    assert result is False
    assert len(client.buy_calls) == 0
    audit_log = tmp_path / "bracket_trades.jsonl"
    entries = [json.loads(l) for l in audit_log.read_text().splitlines() if l]
    filtered = [e for e in entries if e.get("type") == "SIGNAL_FILTERED"]
    assert len(filtered) == 1
    assert "GAP_TO_CEILING" in filtered[0]["reason"]


def test_entry_filter_skips_low_minutes(tmp_path) -> None:
    """Signals with too few minutes remaining must be skipped."""
    client = _DummyClient()
    executor = BracketExecutor(_filter_cfg(tmp_path), client)

    low_time_signal = _continuation_signal(minutes_remaining=5.0)
    result = asyncio.run(executor.on_signal(low_time_signal))

    assert result is False
    assert len(client.buy_calls) == 0
    audit_log = tmp_path / "bracket_trades.jsonl"
    entries = [json.loads(l) for l in audit_log.read_text().splitlines() if l]
    filtered = [e for e in entries if e.get("type") == "SIGNAL_FILTERED"]
    assert len(filtered) == 1
    assert "LOW_TIME" in filtered[0]["reason"]


def test_entry_filter_passes_good_continuation_signal(tmp_path) -> None:
    """A continuation signal with good gap and plenty of time must NOT be skipped."""
    client = _DummyClient()
    executor = BracketExecutor(_filter_cfg(tmp_path), client)

    # momentum_price=0.58 → ceiling ≈ 0.4125; opposite_price=0.43 → gap ≈ 0.0175 < 0.025
    # minutes_remaining=12.0 > 7.0; entry_model="continuation"
    good_signal = _continuation_signal(opposite_price=0.43, minutes_remaining=12.0)
    result = asyncio.run(executor.on_signal(good_signal))

    assert result is True
    assert len(client.buy_calls) == 1


def test_entry_filter_check_all_three_rules_independently(tmp_path) -> None:
    """Verify each rule triggers independently when others are satisfied."""
    def _check(signal, extra_cfg=None) -> tuple[bool, str]:
        """Run filter standalone without placing orders."""
        kw = {} if extra_cfg is None else extra_cfg
        cfg = _filter_cfg(tmp_path, **kw)
        executor = BracketExecutor(cfg, _DummyClient())
        skip, reason = executor._check_entry_filter(signal)
        return skip, reason

    # Rule 1: lag model
    skip, reason = _check(_signal_event())  # entry_model="lag" by default
    assert skip is True and "LAG_MODEL" in reason

    # Rule 2: large gap (continuation, gap > 0.025)
    skip, reason = _check(_continuation_signal(opposite_price=0.46))
    assert skip is True and "GAP_TO_CEILING" in reason

    # Rule 3: low time (continuation, normal gap, low minutes)
    skip, reason = _check(_continuation_signal(minutes_remaining=4.0))
    assert skip is True and "LOW_TIME" in reason

    # All rules pass
    skip, reason = _check(_continuation_signal(opposite_price=0.43, minutes_remaining=12.0))
    assert skip is False and reason == ""


# ---------------------------------------------------------------------------
# Resting P2 correctness — double-count, partial fill, arm→breach direct
# ---------------------------------------------------------------------------


def test_resting_fill_then_window_close_pnl_not_doubled(tmp_path, monkeypatch) -> None:
    """
    Full end-to-end: resting P2 fills during the window, window then closes.
    actual_pnl_usd must be written exactly once (at settlement in
    on_window_close), never pre-written by the poll path.
    """
    from src.fees import taker_fee as _tf

    client = _DummyClient()
    executor = BracketExecutor(_resting_cfg(tmp_path), client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.58
    pos.p2_token_id = "no-1"
    pos.p2_shares = 10.0
    pos.p2_price = 0.41
    pos.p2_resting_order_id = "test-p2-fill-wc"
    pos.p2_order_id = "test-p2-fill-wc"
    pos.phase = BracketPhase.PHASE2_PENDING
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    # Step 1: resting order fills during window
    client.next_buy_result = {
        "exchange_order_id": "test-p2-fill-wc",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.41,
        "remaining_size": 0.0,
    }
    asyncio.run(executor._poll_phase2_resting_order(pos))
    assert pos.phase == BracketPhase.BRACKET_COMPLETE

    # Poll path must NOT write PnL — it should still be 0.0
    assert pos.actual_pnl_usd == pytest.approx(0.0, abs=1e-6), (
        f"Poll path must not pre-write PnL; got {pos.actual_pnl_usd}"
    )

    # Step 2: window closes — this is where PnL must be written exactly once
    asyncio.run(executor.on_window_close(1_700_000_000, "BTC", yes_won=True))
    summary = executor.take_window_summary(1_700_000_000, "BTC")
    assert summary is not None

    guaranteed = round(
        1.0
        - 0.58 * (1.0 + _tf(0.58))
        - 0.41 * (1.0 + _tf(0.41)),
        6,
    )
    expected_pnl = round(guaranteed * 10.0, 4)
    assert summary["actual_pnl_usd"] == pytest.approx(expected_pnl, abs=1e-3), (
        f"PnL doubled: expected {expected_pnl}, got {summary['actual_pnl_usd']}"
    )


def test_phase2_resting_partial_fill_cancel_records_partial_hedge(tmp_path) -> None:
    """
    Exchange partially fills (3/10) then cancels a GTC resting order.
    _poll_phase2_resting_order must record p2_partial_filled_shares=3,
    clear the order IDs, and fall back to PHASE1_FILLED.
    """
    client = _DummyClient()
    executor = BracketExecutor(_resting_cfg(tmp_path), client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.58
    pos.p2_shares = 10.0
    pos.p2_price = 0.41
    pos.p2_resting_order_id = "test-partial-cancel"
    pos.p2_order_id = "test-partial-cancel"
    pos.phase = BracketPhase.PHASE2_PENDING

    client.next_buy_result = {
        "exchange_order_id": "test-partial-cancel",
        "status": "CANCELLED",
        "filled_size": 3.0,
        "average_fill_price": 0.41,
        "remaining_size": 7.0,
    }
    asyncio.run(executor._poll_phase2_resting_order(pos))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.p2_partial_filled_shares == pytest.approx(3.0, abs=1e-6)
    assert pos.p2_partial_fill_price == pytest.approx(0.41, abs=1e-4)
    assert pos.p2_resting_order_id == ""
    assert pos.p2_order_id == ""


def test_hard_exit_skips_hedged_shares_after_partial_p2_fill(tmp_path, monkeypatch) -> None:
    """
    With 3 of 10 Phase 1 shares hedged by a partial resting P2 fill,
    hard exit must sell only the 7 unhedged shares, not the full 10.
    Selling the hedged 3 would destroy guaranteed bracket profit.
    """
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-he-partial",
        "status": "MATCHED",
        "filled_size": 7.0,
        "average_fill_price": 0.50,
        "remaining_size": 0.0,
    }
    executor = BracketExecutor(_resting_cfg(tmp_path), client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.58
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_shares = 10.0
    pos.window_close_ts = 2_000.0
    pos.phase = BracketPhase.PHASE1_FILLED
    pos.p2_partial_filled_shares = 3.0
    pos.p2_partial_fill_price = 0.41
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_hard_exit(
        pos, yes_ask=0.50, no_ask=0.50, yes_bid=0.50, no_bid=0.50
    ))

    assert client.sell_calls, "Expected hard exit sell to be placed"
    # Each individual sell attempt must target at most 7 unhedged shares
    sell_sizes = [c["size"] for c in client.sell_calls]
    assert all(s <= 7.0 + 1e-6 for s in sell_sizes), (
        f"Hard exit targeted more than 7 unhedged shares: {sell_sizes}"
    )


def test_window_close_splits_pnl_between_bracket_and_directional(tmp_path) -> None:
    """
    After 3/10 partial P2 fill + cancel with no hard exit:
    settlement PnL = guaranteed_per_share * 3  (bracketed)
                   + pnl_per_share * 7          (directional, YES wins)
    """
    from src.fees import taker_fee as _tf

    client = _DummyClient()
    executor = BracketExecutor(_resting_cfg(tmp_path), client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.58
    pos.p1_shares = 10.0
    pos.p2_partial_filled_shares = 3.0
    pos.p2_partial_fill_price = 0.41
    pos.phase = BracketPhase.PHASE1_FILLED

    asyncio.run(executor.on_window_close(1_700_000_000, "BTC", yes_won=True))
    summary = executor.take_window_summary(1_700_000_000, "BTC")
    assert summary is not None

    x, y = 0.58, 0.41
    cost_x = x * (1.0 + _tf(x))
    guaranteed = round(1.0 - cost_x - y * (1.0 + _tf(y)), 6)
    bracket_pnl = round(guaranteed * 3.0, 4)
    directional_pnl = (1.0 - cost_x) * 7.0   # YES wins
    expected = round(bracket_pnl + directional_pnl, 4)

    assert summary["actual_pnl_usd"] == pytest.approx(expected, abs=1e-3)


def test_phase2_check_arm_to_breach_without_tighten(tmp_path) -> None:
    """
    The resting order must post on BREACH of the original arm-level safe_price
    even when the TIGHTEN step never fired (market went ARM → BREACH directly,
    skipping target_y_price).  This locks in the documented behavior.
    """
    client = _DummyClient()
    executor = BracketExecutor(_resting_cfg(tmp_path), client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.58
    pos.p2_token_id = "no-1"

    # ARM: no_ask enters the profitable ceiling zone; safe_y ≈ 0.4125
    asyncio.run(executor._check_phase2(pos, yes_ask=0.60, no_ask=0.41))
    assert pos.safe_opposite_price > 0
    assert pos.phase2_tightened is False   # TIGHTEN has NOT fired

    client.next_buy_result = {
        "exchange_order_id": "test-direct-breach",
        "status": "LIVE",
        "filled_size": 0.0,
        "average_fill_price": 0.0,
        "remaining_size": 10.0,
    }

    # BREACH: drop past safe_y - reversal (0.4125 - 0.01 = 0.4025) without
    # passing through target_y_price=0.34 first
    asyncio.run(executor._check_phase2(pos, yes_ask=0.60, no_ask=0.40))

    assert pos.phase == BracketPhase.PHASE2_PENDING
    assert pos.p2_resting_order_id == "test-direct-breach"
    assert pos.phase2_tightened is False   # confirmed: tighten still never fired
    gtc_calls = [c for c in client.buy_calls if c.get("entry_style") == "GTC"]
    assert len(gtc_calls) == 1


def test_phase2_peak_reversal_holds_proven_runner_when_opposite_is_expensive(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        phase2_enabled=True,
        phase2_peak_reversal_mode=True,
        phase2_peak_reversal_cents=0.03,
        proven_runner_opposite_cap=0.45,
        hard_exit_stop_price=0.45,
        crossback_stop_buffer=0.08,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()
    client.sell_calls.clear()

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.safe_opposite_price = 0.34
    pos.phase2_tightened = True
    pos.peak_momentum_price = 0.70
    pos.p2_last_attempt_ts = 0.0
    pos.phase = BracketPhase.PHASE1_FILLED

    asyncio.run(executor._check_phase2(pos, yes_ask=0.65, no_ask=0.52, yes_bid=0.64, no_bid=0.51))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert client.buy_calls == []
    assert client.sell_calls == []


def test_phase2_peak_reversal_safe_runner_requires_configured_pullback(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        phase2_enabled=True,
        phase2_peak_reversal_mode=True,
        phase2_peak_reversal_cents=0.03,
        phase2_safe_peak_reversal_cents=0.01,
        phase2_ideal_peak_reversal_cents=0.0225,
        phase2_entry_style="FOLLOW_TAKER_PARTIAL",
        phase2_fok_entry_buffer=0.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.safe_opposite_price = 0.34
    pos.phase2_tightened = False
    pos.peak_momentum_price = 0.61
    pos.p2_last_attempt_ts = 0.0
    pos.phase = BracketPhase.PHASE1_FILLED
    pos.p1_sell_ready = False

    asyncio.run(executor._check_phase2(pos, yes_ask=0.605, no_ask=0.40, yes_bid=0.60, no_bid=0.39))
    assert client.buy_calls == []

    asyncio.run(executor._check_phase2(pos, yes_ask=0.60, no_ask=0.40, yes_bid=0.59, no_bid=0.39))
    assert len(client.buy_calls) == 1


def test_phase2_peak_reversal_ideal_runner_requires_configured_pullback(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        phase2_enabled=True,
        phase2_peak_reversal_mode=True,
        phase2_peak_reversal_cents=0.03,
        phase2_safe_peak_reversal_cents=0.01,
        phase2_ideal_peak_reversal_cents=0.0225,
        phase2_entry_style="FOLLOW_TAKER_PARTIAL",
        phase2_fok_entry_buffer=0.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.safe_opposite_price = 0.34
    pos.phase2_tightened = True
    pos.peak_momentum_price = 0.72
    pos.p2_last_attempt_ts = 0.0
    pos.phase = BracketPhase.PHASE1_FILLED
    pos.p1_sell_ready = False

    asyncio.run(executor._check_phase2(pos, yes_ask=0.70, no_ask=0.33, yes_bid=0.69, no_bid=0.32))
    assert client.buy_calls == []

    asyncio.run(executor._check_phase2(pos, yes_ask=0.697, no_ask=0.33, yes_bid=0.687, no_bid=0.32))
    assert len(client.buy_calls) == 1


def test_btc_phase2_early_reversal_requires_pullback_threshold(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        phase2_enabled=True,
        phase2_peak_reversal_mode=True,
        phase2_peak_reversal_cents=0.03,
        phase2_safe_peak_reversal_cents=0.01,
        phase2_ideal_peak_reversal_cents=0.0225,
        phase2_entry_style="FOLLOW_TAKER_PARTIAL",
        phase2_fok_entry_buffer=0.0,
        btc_phase2_reversal_enabled=True,
        btc_phase2_consecutive_ticks=3,
        btc_phase2_tick_min_move_pct=0.0001,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()
    monkeypatch.setattr(executor, "_btc_consecutive_adverse_ticks", lambda *args, **kwargs: 3)

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.safe_opposite_price = 0.34
    pos.phase2_tightened = False
    pos.peak_momentum_price = 0.61
    pos.p2_last_attempt_ts = 0.0
    pos.phase = BracketPhase.PHASE1_FILLED
    pos.p1_sell_ready = False

    asyncio.run(executor._check_phase2(pos, yes_ask=0.61, no_ask=0.40, yes_bid=0.60, no_bid=0.39))
    assert client.buy_calls == []
    assert pos.btc_phase2_reversal_fired is False

    asyncio.run(executor._check_phase2(pos, yes_ask=0.60, no_ask=0.40, yes_bid=0.59, no_bid=0.39))
    assert len(client.buy_calls) == 1
    assert pos.btc_phase2_reversal_fired is True


def test_tick_arms_phase2_before_never_armed_exit_stack(tmp_path, monkeypatch) -> None:
    """
    A proven runner that only qualifies via the virtual peak-arm path must arm
    Phase 2 on the real position before the never-armed exits (runner lock /
    crossback / hard exit) get a chance to fire.
    """
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        phase2_enabled=True,
        phase2_peak_reversal_mode=True,
        phase2_peak_reversal_cents=0.03,
        phase2_virtual_arm_from_peak_enabled=True,
        phase2_virtual_arm_buffer_cents=0.02,
        rescue_trigger_drop_cents=0.20,
        runner_profit_lock_enabled=True,
        runner_profit_lock_min_favorable_cents=0.08,
        runner_profit_lock_giveback_cents=0.04,
        hard_exit_stop_price=0.50,
        hard_exit_min_hold_seconds=0.0,
        safe_arm_suspend_stop=True,
        safe_arm_catastrophic_stop_price=0.0,
        crossback_stop_buffer=0.08,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()
    client.sell_calls.clear()
    client.next_sell_errors = ["no fill"] * 20
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_shares = 5.0
    pos.window_close_ts = 2_000.0
    pos.phase = BracketPhase.PHASE1_FILLED
    pos.peak_momentum_price = 0.90
    pos.safe_opposite_price = 0.0
    pos.dipped_below_safe_price = False

    # First tick: market has already reversed badly enough that hard exit would
    # have fired under the old order, but the runner should virtually arm Phase 2
    # before any never-armed exits are allowed to act.
    asyncio.run(executor.tick("BTC", yes_ask=0.38, no_ask=0.87, yes_bid=0.13, no_bid=0.86))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.safe_opposite_price > 0.0
    assert pos.hard_exit_reason == ""

    entries = [json.loads(line) for line in (tmp_path / "bracket_trades.jsonl").read_text().splitlines() if line]
    assert any(e.get("type") == "PHASE2_SAFE_ARMED_VIRTUAL" for e in entries)
    assert not any(e.get("type") == "HARD_EXIT" and e.get("position_id") == pos.position_id for e in entries)


def test_virtual_phase2_arm_not_blocked_at_equal_entry_cap(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        phase2_enabled=True,
        phase2_peak_reversal_mode=True,
        phase2_virtual_arm_from_peak_enabled=True,
        phase2_virtual_arm_buffer_cents=0.02,
        phase2_min_locked_profit_per_share=0.03,
        phase2_max_entry_price=0.55,
        target_y_price=0.33,
        runner_profit_lock_enabled=True,
        runner_profit_lock_min_favorable_cents=0.08,
        runner_profit_lock_giveback_cents=0.04,
        hard_exit_stop_price=0.50,
        hard_exit_min_hold_seconds=0.0,
        safe_arm_suspend_stop=True,
        safe_arm_catastrophic_stop_price=0.0,
        crossback_stop_buffer=0.08,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()
    client.sell_calls.clear()
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_shares = 5.0
    pos.window_close_ts = 2_000.0
    pos.phase = BracketPhase.PHASE1_FILLED
    pos.peak_momentum_price = 0.90
    pos.safe_opposite_price = 0.0
    pos.dipped_below_safe_price = False

    asyncio.run(executor.tick("BTC", yes_ask=0.38, no_ask=0.87, yes_bid=0.13, no_bid=0.86))

    assert pos.safe_opposite_price > 0.0

    entries = [json.loads(line) for line in (tmp_path / "bracket_trades.jsonl").read_text().splitlines() if line]
    assert any(e.get("type") == "PHASE2_SAFE_ARMED_VIRTUAL" for e in entries)


def test_rescue_holds_proven_runner_when_opposite_is_expensive(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        rescue_trigger_drop_cents=0.04,
        rescue_confirm_seconds=0.0,
        proven_runner_opposite_cap=0.45,
        hard_exit_stop_price=0.45,
        crossback_stop_buffer=0.08,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()
    client.sell_calls.clear()

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.phase = BracketPhase.PHASE1_FILLED
    pos.p1_sell_ready = True
    pos.safe_opposite_price = 0.34
    pos.rescue_triggered = True
    pos.rescue_threshold_hit_at = 1_000.0
    pos.rescue_triggered_at = 1_001.0
    pos.peak_momentum_price = 0.70
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_rescue_bracket(
        pos, yes_ask=0.50, no_ask=0.52, yes_bid=0.49, no_bid=0.51
    ))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert client.buy_calls == []
    assert client.sell_calls == []


def test_phase2_failure_keeps_rescue_ceiling_for_proven_runner(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        phase2_enabled=True,
        phase2_entry_style="FOLLOW_TAKER",
        phase2_fok_entry_buffer=0.0,
        phase2_fok_retry_slippage=0.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()
    client.next_buy_errors = ["fok orders could not be fully filled"]

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.safe_opposite_price = 0.34
    pos.phase2_tightened = True
    pos.peak_momentum_price = 0.70
    pos.phase = BracketPhase.PHASE1_FILLED

    asyncio.run(executor._place_phase2(pos, y_price=0.52, fok_ceiling=0.52))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.rescue_deep_cross is False


def test_phase2_budget_blocks_negative_floor_attempt(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        bracket_budget_enabled=True,
        phase2_budget_min_floor_per_share=0.03,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.phase = BracketPhase.PHASE1_FILLED

    asyncio.run(executor._place_phase2(pos, y_price=0.50, fok_ceiling=0.50))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.p2_order_id == ""
    assert client.buy_calls == []


def test_phase2_budget_allows_tiny_floor_miss_with_tolerance(tmp_path) -> None:
    client = _DummyClient()
    client.next_buy_result = {
        "exchange_order_id": "test-order-2",
        "status": "MATCHED",
        "filled_size": 10.0,
        "average_fill_price": 0.4129,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=10.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        bracket_budget_enabled=True,
        phase2_budget_min_floor_per_share=0.03,
        phase2_budget_floor_tolerance_per_share=0.0005,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.phase = BracketPhase.PHASE1_FILLED

    asyncio.run(executor._place_phase2(pos, y_price=0.4129, fok_ceiling=0.4129))

    assert len(client.buy_calls) == 1
    assert client.buy_calls[0]["price"] == pytest.approx(0.4129)
    assert pos.p2_order_id == "test-order-2"


def test_phase2_follow_taker_partial_tracks_partial_fill(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        phase2_entry_style="FOLLOW_TAKER_PARTIAL",
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()
    client.next_buy_result = {
        "exchange_order_id": "test-order-partial",
        "status": "MATCHED",
        "filled_size": 3.0,
        "average_fill_price": 0.42,
        "remaining_size": 2.0,
    }

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.phase = BracketPhase.PHASE1_FILLED

    asyncio.run(executor._place_phase2(pos, y_price=0.42, fok_ceiling=0.42))

    assert len(client.buy_calls) == 1
    assert client.buy_calls[0]["entry_style"] == "FOLLOW_TAKER_PARTIAL"
    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.p2_partial_filled_shares == pytest.approx(3.0)
    assert pos.p2_partial_fill_price == pytest.approx(0.42)
    assert pos.p2_last_attempt_ts == 0.0


def test_phase2_follow_taker_partial_zero_fill_retries_bounded_ladder(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        phase2_entry_style="FOLLOW_TAKER_PARTIAL",
        phase2_fok_entry_buffer=0.04,
        phase2_fok_retry_slippage=0.02,
        bracket_budget_enabled=True,
        phase2_budget_min_floor_per_share=-0.20,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()
    client.next_buy_results = [
        {
            "exchange_order_id": "test-order-zero",
            "status": "CANCELLED",
            "filled_size": 0.0,
            "average_fill_price": 0.0,
            "remaining_size": 5.0,
        },
        {
            "exchange_order_id": "test-order-retry-fill",
            "status": "MATCHED",
            "filled_size": 5.0,
            "average_fill_price": 0.41,
            "remaining_size": 0.0,
        },
    ]

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.phase = BracketPhase.PHASE1_FILLED

    asyncio.run(
        executor._place_phase2(
            pos,
            y_price=0.33,
            fok_ceiling=0.37,
            budget_min_floor_override=-0.20,
            attempt_context="TEST_ZERO_FILL_LADDER",
        )
    )

    assert len(client.buy_calls) == 2
    assert client.buy_calls[0]["price"] == pytest.approx(0.37)
    assert client.buy_calls[1]["price"] == pytest.approx(0.39)
    assert pos.phase == BracketPhase.BRACKET_COMPLETE
    assert pos.p2_fill_price == pytest.approx(0.41)


def test_phase2_uses_live_reversal_price_not_stale_safe_anchor(tmp_path) -> None:
    client = _DummyClient()
    client.next_buy_result = {
        "exchange_order_id": "test-order-live-band",
        "status": "MATCHED",
        "filled_size": 5.0,
        "average_fill_price": 0.45,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        phase2_entry_style="FOLLOW_TAKER_PARTIAL",
        phase2_fok_entry_buffer=0.0,
        bracket_budget_enabled=True,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.safe_opposite_price = 0.35
    pos.phase = BracketPhase.PHASE1_FILLED

    asyncio.run(
        executor._place_phase2(
            pos,
            y_price=0.45,
            fok_ceiling=0.50,
            budget_min_floor_override=-0.02,
            attempt_context="TEST_LIVE_BAND",
        )
    )

    assert len(client.buy_calls) == 1
    assert client.buy_calls[0]["entry_style"] == "FOLLOW_TAKER_PARTIAL"
    assert client.buy_calls[0]["price"] == pytest.approx(0.45)
    assert pos.p2_fill_price == pytest.approx(0.45)


def test_phase2_reversal_ladder_steps_from_profit_to_flat_for_safe_y(tmp_path) -> None:
    client = _DummyClient()
    client.next_buy_result = {
        "exchange_order_id": "test-order-safe-ladder",
        "status": "MATCHED",
        "filled_size": 5.0,
        "average_fill_price": 0.41,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        phase2_entry_style="FOLLOW_TAKER_PARTIAL",
        phase2_fok_entry_buffer=0.01,
        bracket_budget_enabled=True,
        phase2_budget_min_floor_per_share=0.03,
        phase2_reversal_budget_ladder_enabled=True,
        phase2_reversal_flat_floor_per_share=0.0,
        phase2_reversal_safe_loss_floor_per_share=-0.05,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.56
    pos.safe_opposite_price = 0.4029
    pos.phase = BracketPhase.PHASE1_FILLED

    outcome = asyncio.run(
        executor._place_phase2_reversal_ladder(
            pos,
            y_price=0.40,
            fok_ceiling=0.47,
            attempt_context="TEST_SAFE_REVERSAL",
        )
    )

    assert outcome == "BRACKET_COMPLETE"
    assert len(client.buy_calls) == 1
    assert client.buy_calls[0]["price"] == pytest.approx(0.41)
    assert pos.p2_fill_price == pytest.approx(0.41)


def test_phase2_reversal_ladder_uses_tighter_ideal_loss_floor(tmp_path) -> None:
    client = _DummyClient()
    client.next_buy_result = {
        "exchange_order_id": "test-order-ideal-ladder",
        "status": "MATCHED",
        "filled_size": 5.0,
        "average_fill_price": 0.45,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        phase2_entry_style="FOLLOW_TAKER_PARTIAL",
        phase2_fok_entry_buffer=0.01,
        bracket_budget_enabled=True,
        phase2_budget_min_floor_per_share=0.03,
        phase2_reversal_budget_ladder_enabled=True,
        phase2_reversal_flat_floor_per_share=0.0,
        phase2_reversal_safe_loss_floor_per_share=-0.05,
        phase2_reversal_ideal_loss_floor_per_share=-0.03,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.56
    pos.safe_opposite_price = 0.36
    pos.phase2_tightened = True
    pos.phase = BracketPhase.PHASE1_FILLED

    outcome = asyncio.run(
        executor._place_phase2_reversal_ladder(
            pos,
            y_price=0.44,
            fok_ceiling=0.47,
            attempt_context="TEST_IDEAL_REVERSAL",
        )
    )

    assert outcome == "BRACKET_COMPLETE"
    assert len(client.buy_calls) == 1
    assert client.buy_calls[0]["price"] == pytest.approx(0.45)
    assert pos.p2_fill_price == pytest.approx(0.45)


def test_phase2_rearms_after_missed_safe_attempt_then_later_ideal_extension(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_buy_result = {
        "exchange_order_id": "test-order-phase2-rearm",
        "status": "MATCHED",
        "filled_size": 5.0,
        "average_fill_price": 0.34,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        phase2_enabled=True,
        phase2_entry_style="FOLLOW_TAKER_PARTIAL",
        phase2_peak_reversal_mode=True,
        phase2_peak_reversal_cents=0.03,
        phase2_fok_entry_buffer=0.01,
        phase2_target_profit_per_share=0.08,
        bracket_budget_enabled=True,
        phase2_budget_min_floor_per_share=0.03,
        phase2_reversal_budget_ladder_enabled=True,
        phase2_reversal_flat_floor_per_share=0.0,
        phase2_reversal_safe_loss_floor_per_share=-0.05,
        phase2_reversal_ideal_loss_floor_per_share=-0.03,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()
    client.sell_calls.clear()
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_100.0)

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.56
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = False
    pos.phase = BracketPhase.PHASE1_FILLED
    pos.p1_shares = 5.0
    pos.window_close_ts = 2_000.0
    pos.safe_opposite_price = 0.4029
    pos.phase2_tightened = False
    pos.peak_momentum_price = 0.75
    pos.p2_last_attempt_ts = 1_010.0
    pos.p2_last_attempt_peak_momentum_price = 0.65
    pos.p2_last_attempt_was_tightened = False

    asyncio.run(executor._check_phase2(pos, yes_ask=0.72, no_ask=0.33, yes_bid=0.71, no_bid=0.32))

    assert pos.phase == BracketPhase.BRACKET_COMPLETE
    assert pos.phase2_tightened is True
    assert len(client.buy_calls) == 1
    assert client.buy_calls[0]["price"] == pytest.approx(0.34)

    entries = [json.loads(line) for line in (tmp_path / "bracket_trades.jsonl").read_text().splitlines() if line]
    assert any(e.get("type") == "PHASE2_REARMED_LATER_RUNNER" for e in entries)


def test_phase2_later_runner_rearm_only_happens_once(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        phase2_enabled=True,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.phase = BracketPhase.PHASE1_FILLED
    pos.safe_opposite_price = 0.40
    pos.p2_last_attempt_ts = 1_000.0
    pos.p2_last_attempt_peak_momentum_price = 0.65
    pos.p2_last_attempt_was_tightened = False
    pos.peak_momentum_price = 0.75
    pos.phase2_tightened = True

    executor._maybe_rearm_phase2_after_later_runner(pos)

    assert pos.p2_later_runner_rearmed is True
    assert pos.p2_later_runner_rearm_used is True

    pos.p2_later_runner_rearmed = False
    pos.p2_last_attempt_ts = 1_100.0
    pos.p2_last_attempt_peak_momentum_price = 0.75
    pos.p2_last_attempt_was_tightened = True
    pos.peak_momentum_price = 0.85

    executor._maybe_rearm_phase2_after_later_runner(pos)

    assert pos.p2_later_runner_rearmed is False


def test_phase0_early_hedge_uses_live_partial_taker_buy(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_buy_result = {
        "exchange_order_id": "test-phase0-hedge-buy",
        "status": "MATCHED",
        "filled_size": 5.0,
        "average_fill_price": 0.50,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        bracket_budget_enabled=True,
        phase2_entry_style="FOLLOW_TAKER_PARTIAL",
        phase2_fok_entry_buffer=0.0,
        phase0_early_hedge_enabled=True,
        phase0_early_hedge_buffer_cents=0.06,
        phase0_early_hedge_min_floor_per_share=-0.10,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = False
    pos.phase = BracketPhase.PHASE1_FILLED

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_010.0)
    asyncio.run(
        executor._check_phase0_early_hedge(
            pos,
            yes_ask=0.49,
            no_ask=0.50,
            yes_bid=0.48,
            no_bid=0.49,
        )
    )

    assert len(client.buy_calls) == 1
    assert client.buy_calls[0]["entry_style"] == "FOLLOW_TAKER_PARTIAL"
    assert client.buy_calls[0]["price"] == pytest.approx(0.50)
    assert pos.reversal_action == "FAK_BUY_OPPOSITE"
    assert pos.reversal_momentum_price == pytest.approx(0.49)
    assert pos.phase == BracketPhase.BRACKET_COMPLETE


def test_phase0_early_hedge_zero_fill_retries_bounded_ladder(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        bracket_budget_enabled=True,
        phase2_entry_style="FOLLOW_TAKER_PARTIAL",
        phase2_fok_entry_buffer=0.0,
        phase2_fok_retry_slippage=0.02,
        phase0_early_hedge_enabled=True,
        phase0_early_hedge_buffer_cents=0.06,
        phase0_early_hedge_min_floor_per_share=-0.10,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()
    client.next_buy_results = [
        {
            "exchange_order_id": "test-phase0-zero",
            "status": "CANCELLED",
            "filled_size": 0.0,
            "average_fill_price": 0.0,
            "remaining_size": 5.0,
        },
        {
            "exchange_order_id": "test-phase0-fill",
            "status": "MATCHED",
            "filled_size": 5.0,
            "average_fill_price": 0.52,
            "remaining_size": 0.0,
        },
    ]

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = False
    pos.phase = BracketPhase.PHASE1_FILLED

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_010.0)
    asyncio.run(
        executor._check_phase0_early_hedge(
            pos,
            yes_ask=0.49,
            no_ask=0.50,
            yes_bid=0.48,
            no_bid=0.49,
        )
    )

    assert len(client.buy_calls) == 2
    assert client.buy_calls[0]["price"] == pytest.approx(0.50)
    assert client.buy_calls[1]["price"] == pytest.approx(0.52)
    assert pos.phase == BracketPhase.BRACKET_COMPLETE


def test_phase0_early_hedge_escalates_from_normal_to_disaster_budget(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_buy_result = {
        "exchange_order_id": "test-phase0-disaster-fill",
        "status": "MATCHED",
        "filled_size": 5.0,
        "average_fill_price": 0.54,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        bracket_budget_enabled=True,
        phase2_entry_style="FOLLOW_TAKER_PARTIAL",
        phase2_fok_entry_buffer=0.0,
        phase2_budget_floor_tolerance_per_share=0.0005,
        phase0_early_hedge_enabled=True,
        phase0_early_hedge_buffer_cents=0.06,
        phase0_early_hedge_min_floor_per_share=-0.10,
        rescue_catastrophe_budget_min_floor_per_share=-0.15,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = False
    pos.phase = BracketPhase.PHASE1_FILLED

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_010.0)
    asyncio.run(
        executor._check_phase0_early_hedge(
            pos,
            yes_ask=0.47,
            no_ask=0.54,
            yes_bid=0.46,
            no_bid=0.53,
        )
    )

    assert len(client.buy_calls) == 1
    assert client.buy_calls[0]["price"] == pytest.approx(0.54)
    assert pos.phase == BracketPhase.BRACKET_COMPLETE


def test_phase0_early_hedge_fak_no_match_exception_retries_next_price(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        bracket_budget_enabled=True,
        phase2_entry_style="FOLLOW_TAKER_PARTIAL",
        phase2_fok_entry_buffer=0.0,
        phase2_fok_retry_slippage=0.02,
        phase0_early_hedge_enabled=True,
        phase0_early_hedge_buffer_cents=0.06,
        phase0_early_hedge_min_floor_per_share=-0.10,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    client.buy_calls.clear()
    client.next_buy_errors = ["no orders found to match with FAK order"]
    client.next_buy_result = {
        "exchange_order_id": "test-phase0-fak-retry-fill",
        "status": "MATCHED",
        "filled_size": 5.0,
        "average_fill_price": 0.52,
        "remaining_size": 0.0,
    }

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = False
    pos.phase = BracketPhase.PHASE1_FILLED

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_010.0)
    asyncio.run(
        executor._check_phase0_early_hedge(
            pos,
            yes_ask=0.49,
            no_ask=0.50,
            yes_bid=0.48,
            no_bid=0.49,
        )
    )

    assert len(client.buy_calls) == 2
    assert client.buy_calls[0]["price"] == pytest.approx(0.50)
    assert client.buy_calls[1]["price"] == pytest.approx(0.52)
    assert pos.phase == BracketPhase.BRACKET_COMPLETE


def test_window_summary_carries_phase_reach_and_reversal_markers(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.phase = BracketPhase.PHASE1_FILLED
    pos.p1_fill_price = 0.55
    pos.phase1_reached_momentum_price = 0.61
    pos.phase2_reached_momentum_price = 0.69
    pos.peak_momentum_price = 0.72
    pos.reversal_peak_momentum_price = 0.72
    pos.reversal_momentum_price = 0.67
    pos.reversal_action = "FAK_BUY_OPPOSITE"
    pos.reversal_action_attempt_price = 0.42
    pos.reversal_action_fill_price = 0.41

    executor._store_window_summary(pos)
    summary = executor.take_window_summary(pos.window_ts, "BTC")

    assert summary is not None
    assert summary["phase1_reached_momentum_price"] == pytest.approx(0.61)
    assert summary["phase2_reached_momentum_price"] == pytest.approx(0.69)
    assert summary["reversal_peak_momentum_price"] == pytest.approx(0.72)
    assert summary["reversal_momentum_price"] == pytest.approx(0.67)
    assert summary["reversal_action"] == "FAK_BUY_OPPOSITE"
    assert summary["reversal_action_attempt_price"] == pytest.approx(0.42)
    assert summary["reversal_action_fill_price"] == pytest.approx(0.41)


def test_rescue_budget_blocks_ugly_pre_sell_buy(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        rescue_trigger_drop_cents=0.20,
        rescue_max_no_price=0.35,
        rescue_emergency_pre_sell_cap=0.65,
        bracket_budget_enabled=True,
        rescue_emergency_budget_min_floor_per_share=-0.10,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = False
    pos.rescue_triggered = True
    pos.rescue_threshold_hit_at = 1_000.0
    pos.rescue_triggered_at = 1_001.0

    asyncio.run(executor._check_rescue_bracket(
        pos,
        yes_ask=0.33,
        no_ask=0.65,
        yes_bid=0.32,
        no_bid=0.64,
    ))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert client.sell_calls == []
    assert len(client.buy_calls) == 1


# ---------------------------------------------------------------------------
# _cancel_resting_p2_and_reconcile — cancel-time partial fill reconciliation
# ---------------------------------------------------------------------------


def test_hard_exit_reconciles_partial_resting_fill_on_cancel(
    tmp_path, monkeypatch
) -> None:
    """
    When hard exit fires against a live resting P2 GTC order that was already
    partially filled at the exchange, _cancel_resting_p2_and_reconcile must
    fetch the post-cancel status, record the partial hedge in p2_partial_*,
    and hard exit must sell only the unhedged remainder (7 of 10 shares).

    This closes the gap where _cancel_order alone (no status fetch) silently
    discards partial fills on the hard-exit cancel path.
    """
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-he-reconcile",
        "status": "MATCHED",
        "filled_size": 7.0,
        "average_fill_price": 0.50,
        "remaining_size": 0.0,
    }
    executor = BracketExecutor(_resting_cfg(tmp_path), client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.58
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.p1_shares = 10.0
    pos.window_close_ts = 2_000.0
    # Simulate a live resting P2 order that has been partially filled (3/10 shares)
    pos.p2_resting_order_id = "test-p2-resting-he"
    pos.p2_order_id = "test-p2-resting-he"
    pos.p2_shares = 10.0
    pos.p2_price = 0.40
    pos.phase = BracketPhase.PHASE2_PENDING

    # get_order_status returns: CANCELLED with 3 partial shares filled
    client.next_buy_result = {
        "exchange_order_id": "test-p2-resting-he",
        "status": "CANCELLED",
        "filled_size": 3.0,
        "average_fill_price": 0.40,
        "remaining_size": 7.0,
    }
    # Settlement window is 120s; set time to p1_filled_at + 150s so p1_sell_ready
    # passes the guard added in the settlement-window fix (prevents hard exit
    # cancelling resting P2 before sells are unblocked).
    pos.p1_sell_ready = True
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_150.0)

    # mark=0.48 triggers stop (≤ 0.50) from PHASE2_PENDING
    asyncio.run(executor._check_hard_exit(
        pos, yes_ask=0.48, no_ask=0.48, yes_bid=0.48, no_bid=0.48,
    ))

    # Reconcile must have captured the partial hedge
    assert pos.p2_partial_filled_shares == pytest.approx(3.0), (
        f"Expected partial hedge of 3.0; got {pos.p2_partial_filled_shares}"
    )
    assert pos.p2_partial_fill_price == pytest.approx(0.40)

    # Resting order IDs must be cleared after reconcile
    assert pos.p2_resting_order_id == ""
    assert pos.p2_order_id == ""

    # Hard exit must have sold only the 7 unhedged shares
    assert client.sell_calls, "Expected hard exit sell to be placed"
    sell_sizes = [c["size"] for c in client.sell_calls]
    assert all(s <= 7.0 + 1e-6 for s in sell_sizes), (
        f"Hard exit targeted more than 7 unhedged shares: {sell_sizes}"
    )
    total_sold = sum(sell_sizes)
    assert total_sold == pytest.approx(7.0, abs=1e-6), (
        f"Expected 7 shares sold (unhedged); got {total_sold}"
    )


def test_window_close_reconciles_pending_rescue_sell_fill(tmp_path) -> None:
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-rescue-pending",
        "status": "MATCHED",
        "filled_size": 5.0,
        "average_fill_price": 0.48,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.58
    pos.p1_shares = 5.0
    pos.rescue_sell_pending_order_id = "test-sell-rescue-pending"
    pos.rescue_sell_pending_shares = 5.0
    pos.rescue_sell_pending_price = 0.48
    pos.phase = BracketPhase.PHASE1_FILLED

    asyncio.run(executor.on_window_close(1_700_000_000, "BTC", yes_won=False))

    summary = executor.take_window_summary(1_700_000_000, "BTC")
    assert summary is not None
    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.p1_shares == 0.0
    assert pos.rescue_sell_pending_order_id == ""
    assert summary["phase"] == BracketPhase.HARD_EXITED.value
    assert summary["actual_pnl_usd"] == pytest.approx(-0.5429, abs=1e-4)


def test_rescue_recovery_cancels_latched_rescue_before_forced_sell(tmp_path) -> None:
    """
    If rescue latched during the no-sell settlement window but price has already
    recovered above the normal pre-arm danger zone by the time sells unblock,
    rescue must stand down and hand the trade back to the normal OG flow.
    """
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        rescue_trigger_drop_cents=0.20,
        rescue_max_no_price=0.35,
        crossback_stop_buffer=0.08,
        hard_exit_stop_price=0.45,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.p1_sell_ready = True
    pos.rescue_triggered = True
    pos.rescue_threshold_hit_at = 1000.0
    pos.rescue_triggered_at = 1001.0
    pos.window_close_ts = 2_000.0

    # YES position recovered well above the pre-arm danger zone.
    asyncio.run(executor._check_rescue_bracket(
        pos,
        yes_ask=0.49,
        no_ask=0.51,
        yes_bid=0.48,
        no_bid=0.50,
    ))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.rescue_triggered is False
    assert pos.rescue_threshold_hit_at == 0.0
    assert pos.rescue_triggered_at == 0.0
    assert client.sell_calls == []
    assert len(client.buy_calls) == 1
    assert client.buy_calls[0]["token_id"] == "yes-1"
    assert client.buy_calls[0]["price"] == 0.58
    assert client.buy_calls[0]["size"] == 5.0
    assert client.buy_calls[0]["entry_style"] == "FOLLOW_TAKER"


def test_rescue_still_forces_sell_when_recovery_never_happened(tmp_path) -> None:
    """
    The recovery reset must not disable the intended sell-path rescue on trades
    that are still deeply broken when sell-ready arrives.
    """
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-rescue-still-bad",
        "status": "MATCHED",
        "filled_size": 5.0,
        "average_fill_price": 0.20,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        rescue_trigger_drop_cents=0.20,
        rescue_max_no_price=0.35,
        crossback_stop_buffer=0.08,
        hard_exit_stop_price=0.45,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.p1_sell_ready = True
    pos.rescue_triggered = True
    pos.rescue_threshold_hit_at = 1000.0
    pos.rescue_triggered_at = 1001.0
    pos.window_close_ts = 2_000.0

    asyncio.run(executor._check_rescue_bracket(
        pos,
        yes_ask=0.21,
        no_ask=0.80,
        yes_bid=0.20,
        no_bid=0.79,
    ))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.rescue_triggered is True
    assert client.sell_calls, "Expected rescue sell to still be attempted"


def test_rescue_emergency_buy_pre_sell_ready_uses_wider_cap(tmp_path) -> None:
    client = _DummyClient()
    client.next_buy_result = {
        "exchange_order_id": "test-rescue-emergency-buy",
        "status": "MATCHED",
        "filled_size": 5.0,
        "average_fill_price": 0.60,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        rescue_trigger_drop_cents=0.20,
        rescue_max_no_price=0.35,
        rescue_emergency_pre_sell_cap=0.65,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.p1_sell_ready = False
    pos.rescue_triggered = True
    pos.rescue_threshold_hit_at = 1000.0
    pos.rescue_triggered_at = 1001.0

    asyncio.run(executor._check_rescue_bracket(
        pos,
        yes_ask=0.30,
        no_ask=0.60,
        yes_bid=0.29,
        no_bid=0.59,
    ))

    assert pos.phase == BracketPhase.BRACKET_COMPLETE
    assert len(client.buy_calls) == 2
    assert client.buy_calls[-1]["token_id"] == "no-1"
    assert client.buy_calls[-1]["price"] == pytest.approx(0.65)
    assert client.buy_calls[-1]["size"] == pytest.approx(5.0)
    assert client.buy_calls[-1]["entry_style"] == "FOLLOW_TAKER_PARTIAL"


def test_rescue_proven_runner_uses_strict_cap_even_before_sell_ready(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        rescue_trigger_drop_cents=0.20,
        rescue_max_no_price=0.35,
        rescue_emergency_pre_sell_cap=0.65,
        proven_runner_rescue_strict_cap_only=True,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.p1_sell_ready = False
    pos.safe_opposite_price = 0.42
    pos.peak_momentum_price = 0.62
    pos.rescue_triggered = True
    pos.rescue_threshold_hit_at = 1000.0
    pos.rescue_triggered_at = 1001.0

    asyncio.run(executor._check_rescue_bracket(
        pos,
        yes_ask=0.30,
        no_ask=0.60,
        yes_bid=0.29,
        no_bid=0.59,
    ))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert len(client.buy_calls) == 1
    assert client.sell_calls == []


def test_rescue_grace_prefers_emergency_buy_over_dead_book_sell(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_buy_result = {
        "exchange_order_id": "test-rescue-grace-buy",
        "status": "MATCHED",
        "filled_size": 5.0,
        "average_fill_price": 0.60,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        rescue_trigger_drop_cents=0.20,
        rescue_max_no_price=0.35,
        rescue_emergency_pre_sell_cap=0.65,
        rescue_post_sell_ready_grace_seconds=15.0,
        rescue_post_sell_ready_dead_bid_floor=0.20,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_125.0)

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.rescue_triggered = True
    pos.rescue_threshold_hit_at = 1000.0
    pos.rescue_triggered_at = 1001.0

    asyncio.run(executor._check_rescue_bracket(
        pos,
        yes_ask=0.18,
        no_ask=0.60,
        yes_bid=0.18,
        no_bid=0.59,
    ))

    assert client.sell_calls == []
    assert len(client.buy_calls) == 2
    assert client.buy_calls[-1]["token_id"] == "no-1"
    assert client.buy_calls[-1]["price"] == pytest.approx(0.65)
    assert pos.phase == BracketPhase.BRACKET_COMPLETE
    assert client.buy_calls[-1]["entry_style"] == "FOLLOW_TAKER_PARTIAL"


def test_rescue_grace_hold_latches_and_blocks_post_grace_forced_sell(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        rescue_trigger_drop_cents=0.20,
        rescue_max_no_price=0.35,
        rescue_emergency_pre_sell_cap=0.65,
        rescue_pre_sell_catastrophe_cap=0.70,
        rescue_post_sell_ready_grace_seconds=15.0,
        rescue_post_sell_ready_dead_bid_floor=0.20,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.rescue_triggered = True
    pos.rescue_threshold_hit_at = 1000.0
    pos.rescue_triggered_at = 1001.0

    # Inside the short post-unlock grace, the book is dead and the opposite side
    # is above even the bounded emergency cap. We should latch hold-only here.
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_125.0)
    asyncio.run(executor._check_rescue_bracket(
        pos,
        yes_ask=0.06,
        no_ask=0.94,
        yes_bid=0.06,
        no_bid=0.93,
    ))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.rescue_sell_hold_only is True
    assert client.sell_calls == []
    assert len(client.buy_calls) == 1

    # After grace expires, the bot must not revert to the old
    # "ceiling blocked -> force sell at any bid" path.
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_136.0)
    asyncio.run(executor._check_rescue_bracket(
        pos,
        yes_ask=0.05,
        no_ask=0.95,
        yes_bid=0.05,
        no_bid=0.94,
    ))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.rescue_sell_hold_only is True
    assert client.sell_calls == []
    assert len(client.buy_calls) == 1


def test_rescue_catastrophe_cap_waits_until_late_locked_window(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        rescue_trigger_drop_cents=0.20,
        rescue_max_no_price=0.35,
        rescue_emergency_pre_sell_cap=0.65,
        rescue_pre_sell_catastrophe_cap=0.70,
        rescue_pre_sell_catastrophe_last_seconds=20.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_040.0)

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = False
    pos.rescue_triggered = True
    pos.rescue_threshold_hit_at = 1000.0
    pos.rescue_triggered_at = 1001.0

    asyncio.run(executor._check_rescue_bracket(
        pos,
        yes_ask=0.33,
        no_ask=0.69,
        yes_bid=0.32,
        no_bid=0.68,
    ))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert len(client.buy_calls) == 1


def test_rescue_catastrophe_cap_buys_late_in_locked_window(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_buy_result = {
        "exchange_order_id": "test-rescue-catastrophe-buy",
        "status": "MATCHED",
        "filled_size": 5.0,
        "average_fill_price": 0.69,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        rescue_trigger_drop_cents=0.20,
        rescue_max_no_price=0.35,
        rescue_emergency_pre_sell_cap=0.65,
        rescue_pre_sell_catastrophe_cap=0.70,
        rescue_pre_sell_catastrophe_last_seconds=20.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_105.0)

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = False
    pos.rescue_triggered = True
    pos.rescue_threshold_hit_at = 1000.0
    pos.rescue_triggered_at = 1001.0

    asyncio.run(executor._check_rescue_bracket(
        pos,
        yes_ask=0.33,
        no_ask=0.69,
        yes_bid=0.32,
        no_bid=0.68,
    ))

    assert pos.phase == BracketPhase.BRACKET_COMPLETE
    assert len(client.buy_calls) == 2
    assert client.buy_calls[-1]["token_id"] == "no-1"
    assert client.buy_calls[-1]["price"] == pytest.approx(0.70)
    assert client.buy_calls[-1]["size"] == pytest.approx(5.0)


def test_rescue_pre_sell_catastrophe_override_hedges_when_it_beats_washout(tmp_path) -> None:
    client = _DummyClient()
    client.next_buy_result = {
        "exchange_order_id": "test-rescue-washout-override",
        "status": "MATCHED",
        "filled_size": 5.0,
        "average_fill_price": 0.73,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        rescue_trigger_drop_cents=0.20,
        rescue_max_no_price=0.35,
        rescue_emergency_pre_sell_cap=0.01,
        rescue_pre_sell_catastrophe_cap=0.01,
        bracket_budget_enabled=True,
        rescue_budget_min_floor_per_share=-0.08,
        rescue_emergency_budget_min_floor_per_share=-0.10,
        rescue_catastrophe_budget_min_floor_per_share=-0.15,
        rescue_pre_sell_catastrophe_max_loss_per_share=0.25,
        rescue_pre_sell_catastrophe_min_improvement_per_share=0.10,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.48
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = False
    pos.rescue_triggered = True
    pos.rescue_threshold_hit_at = 1_000.0
    pos.rescue_triggered_at = 1_001.0

    asyncio.run(executor._check_rescue_bracket(
        pos,
        yes_ask=0.28,
        no_ask=0.73,
        yes_bid=0.27,
        no_bid=0.72,
    ))

    assert pos.phase == BracketPhase.BRACKET_COMPLETE
    assert len(client.buy_calls) == 2
    assert client.buy_calls[-1]["token_id"] == "no-1"
    assert client.buy_calls[-1]["entry_style"] == "FOLLOW_TAKER_PARTIAL"
    assert client.buy_calls[-1]["price"] == pytest.approx(0.76)


def test_rescue_pre_sell_catastrophe_override_still_blocks_hopeless_washout(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        rescue_trigger_drop_cents=0.20,
        rescue_max_no_price=0.35,
        rescue_emergency_pre_sell_cap=0.01,
        rescue_pre_sell_catastrophe_cap=0.01,
        bracket_budget_enabled=True,
        rescue_budget_min_floor_per_share=-0.08,
        rescue_emergency_budget_min_floor_per_share=-0.10,
        rescue_catastrophe_budget_min_floor_per_share=-0.15,
        rescue_pre_sell_catastrophe_max_loss_per_share=0.25,
        rescue_pre_sell_catastrophe_min_improvement_per_share=0.10,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.48
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = False
    pos.rescue_triggered = True
    pos.rescue_threshold_hit_at = 1_000.0
    pos.rescue_triggered_at = 1_001.0

    asyncio.run(executor._check_rescue_bracket(
        pos,
        yes_ask=0.28,
        no_ask=0.97,
        yes_bid=0.27,
        no_bid=0.96,
    ))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert len(client.buy_calls) == 1
    assert client.sell_calls == []


def test_rescue_dead_book_hold_stops_sell_spiral_after_max_attempts(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        rescue_trigger_drop_cents=0.20,
        rescue_max_no_price=0.35,
        rescue_emergency_pre_sell_cap=0.65,
        rescue_post_sell_ready_grace_seconds=15.0,
        rescue_post_sell_ready_dead_bid_floor=0.20,
        rescue_sell_max_total_attempts=6,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_140.0)

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.rescue_triggered = True
    pos.rescue_threshold_hit_at = 1000.0
    pos.rescue_triggered_at = 1001.0
    pos.rescue_sell_attempt_count = 6

    asyncio.run(executor._check_rescue_bracket(
        pos,
        yes_ask=0.10,
        no_ask=0.70,
        yes_bid=0.10,
        no_bid=0.89,
    ))

    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.rescue_triggered is True
    assert pos.rescue_sell_hold_only is True
    assert client.sell_calls == []
    assert len(client.buy_calls) == 1


def test_rescue_buy_ambiguous_exception_reconciles_without_duplicate_retry(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        rescue_trigger_drop_cents=0.20,
        rescue_max_no_price=0.35,
        rescue_emergency_pre_sell_cap=0.65,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    pos = executor.active_positions()[0]
    client.buy_calls.clear()
    client.next_buy_errors = ["transient post_order response loss"]
    client.next_buy_result = {
        "exchange_order_id": "test-rescue-pending-order",
        "status": "MATCHED",
        "filled_size": 5.0,
        "average_fill_price": 0.60,
        "remaining_size": 0.0,
    }

    pos.p1_fill_price = 0.55
    pos.p1_sell_ready = False
    pos.rescue_triggered = True
    pos.rescue_threshold_hit_at = 1000.0
    pos.rescue_triggered_at = 1001.0
    client.open_orders = [
        {
            "exchange_order_id": "test-rescue-pending-order",
            "client_order_id": f"{pos.position_id}-rescue-buy-0",
            "status": "LIVE",
            "token_id": "no-1",
            "filled_size": 0.0,
            "remaining_size": 5.0,
            "price": 0.60,
        }
    ]

    asyncio.run(executor._check_rescue_bracket(
        pos,
        yes_ask=0.30,
        no_ask=0.60,
        yes_bid=0.29,
        no_bid=0.59,
    ))

    assert pos.phase == BracketPhase.BRACKET_COMPLETE
    assert len(client.buy_calls) == 1
    assert client.buy_calls[0]["client_order_id"] == f"{pos.position_id}-rescue-buy-0"
    assert pos.rescue_buy_pending_client_order_id == ""


def test_rescue_buy_partial_tracks_partial_fill(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        rescue_trigger_drop_cents=0.20,
        rescue_max_no_price=0.35,
        rescue_emergency_pre_sell_cap=0.65,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    pos = executor.active_positions()[0]
    client.buy_calls.clear()
    client.next_buy_result = {
        "exchange_order_id": "test-rescue-partial",
        "status": "MATCHED",
        "filled_size": 3.0,
        "average_fill_price": 0.60,
        "remaining_size": 2.0,
    }

    pos.p1_fill_price = 0.55
    pos.p1_sell_ready = False
    pos.rescue_triggered = True
    pos.rescue_threshold_hit_at = 1000.0
    pos.rescue_triggered_at = 1001.0
    pos.btc_rescue_early_fired = True
    pos.btc_rescue_opp_ask_snapshot = 0.60

    asyncio.run(
        executor._check_rescue_bracket(
            pos,
            yes_ask=0.30,
            no_ask=0.60,
            yes_bid=0.29,
            no_bid=0.59,
        )
    )

    assert len(client.buy_calls) == 1
    assert client.buy_calls[0]["entry_style"] == "FOLLOW_TAKER_PARTIAL"
    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.rescue_filled_shares == pytest.approx(3.0)
    assert pos.rescue_weighted_cost == pytest.approx(1.8)


def test_rescue_buy_zero_fill_retries_bounded_ladder(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        rescue_trigger_drop_cents=0.20,
        rescue_max_no_price=0.35,
        rescue_emergency_pre_sell_cap=0.65,
        phase2_fok_retry_slippage=0.02,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    pos = executor.active_positions()[0]
    client.buy_calls.clear()
    client.next_buy_results = [
        {
            "exchange_order_id": "test-rescue-zero",
            "status": "CANCELLED",
            "filled_size": 0.0,
            "average_fill_price": 0.0,
            "remaining_size": 5.0,
        },
        {
            "exchange_order_id": "test-rescue-fill",
            "status": "MATCHED",
            "filled_size": 5.0,
            "average_fill_price": 0.64,
            "remaining_size": 0.0,
        },
    ]

    pos.p1_fill_price = 0.55
    pos.p1_sell_ready = False
    pos.rescue_triggered = True
    pos.rescue_threshold_hit_at = 1000.0
    pos.rescue_triggered_at = 1001.0
    pos.btc_rescue_early_fired = True
    pos.btc_rescue_opp_ask_snapshot = 0.60

    asyncio.run(
        executor._check_rescue_bracket(
            pos,
            yes_ask=0.30,
            no_ask=0.60,
            yes_bid=0.29,
            no_bid=0.59,
        )
    )

    assert len(client.buy_calls) == 2
    assert client.buy_calls[0]["price"] == pytest.approx(0.63)
    assert client.buy_calls[1]["price"] == pytest.approx(0.65)
    assert pos.phase == BracketPhase.BRACKET_COMPLETE
    assert pos.rescue_filled_shares == pytest.approx(5.0)
    assert pos.rescue_weighted_cost == pytest.approx(3.2)


def test_rescue_buy_pending_blocks_repeat_submission_until_reconciled(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        rescue_trigger_drop_cents=0.20,
        rescue_max_no_price=0.35,
        rescue_emergency_pre_sell_cap=0.65,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    pos = executor.active_positions()[0]
    client.buy_calls.clear()
    client.next_buy_errors = ["transient post_order response loss"]
    client.next_buy_result = {
        "exchange_order_id": "test-rescue-pending-order",
        "status": "LIVE",
        "filled_size": 0.0,
        "average_fill_price": 0.60,
        "remaining_size": 5.0,
    }

    pos.p1_fill_price = 0.55
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = False
    pos.rescue_triggered = True
    pos.rescue_threshold_hit_at = 1000.0
    pos.rescue_triggered_at = 1001.0

    asyncio.run(executor._check_rescue_bracket(
        pos,
        yes_ask=0.30,
        no_ask=0.60,
        yes_bid=0.29,
        no_bid=0.59,
    ))

    assert len(client.buy_calls) == 1
    assert pos.rescue_buy_pending_client_order_id == f"{pos.position_id}-rescue-buy-0"

    client.open_orders = [
        {
            "exchange_order_id": "test-rescue-pending-order",
            "client_order_id": f"{pos.position_id}-rescue-buy-0",
            "status": "LIVE",
            "token_id": "no-1",
            "filled_size": 0.0,
            "remaining_size": 5.0,
            "price": 0.60,
        }
    ]
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_030.0)

    asyncio.run(executor.tick("BTC", yes_ask=0.30, no_ask=0.60, yes_bid=0.29, no_bid=0.59))

    assert len(client.buy_calls) == 1
    assert pos.phase == BracketPhase.PHASE1_FILLED
    assert pos.rescue_buy_pending_client_order_id == f"{pos.position_id}-rescue-buy-0"


def test_window_close_reconciles_partial_resting_fill_on_cancel(
    tmp_path,
) -> None:
    """
    When the window closes against a live resting P2 GTC order that was already
    partially filled at the exchange, _cancel_resting_p2_and_reconcile must
    fetch the post-cancel status, record the partial hedge, and settlement
    must split PnL between the bracketed (3 shares) and directional (7 shares)
    portions.

    This closes the symmetric gap on the window-close cancel path.
    """
    from src.fees import taker_fee as _tf

    client = _DummyClient()
    executor = BracketExecutor(_resting_cfg(tmp_path), client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.58
    pos.p1_shares = 10.0
    # Simulate a live resting P2 order that has been partially filled (3/10 shares)
    pos.p2_resting_order_id = "test-p2-resting-wc"
    pos.p2_order_id = "test-p2-resting-wc"
    pos.p2_shares = 10.0
    pos.p2_price = 0.41
    pos.phase = BracketPhase.PHASE2_PENDING

    # get_order_status returns: CANCELLED with 3 partial shares filled
    client.next_buy_result = {
        "exchange_order_id": "test-p2-resting-wc",
        "status": "CANCELLED",
        "filled_size": 3.0,
        "average_fill_price": 0.41,
        "remaining_size": 7.0,
    }

    asyncio.run(executor.on_window_close(1_700_000_000, "BTC", yes_won=True))
    summary = executor.take_window_summary(1_700_000_000, "BTC")
    assert summary is not None

    # Verify partial hedge was recorded by reconcile
    assert pos.p2_partial_filled_shares == pytest.approx(3.0), (
        f"Reconcile must record partial hedge; got {pos.p2_partial_filled_shares}"
    )
    assert pos.p2_resting_order_id == ""
    assert pos.p2_order_id == ""

    # Settlement must split: 3 bracketed shares + 7 directional shares (YES wins)
    x, y = 0.58, 0.41
    cost_x = x * (1.0 + _tf(x))
    guaranteed = round(1.0 - cost_x - y * (1.0 + _tf(y)), 6)
    bracket_pnl = round(guaranteed * 3.0, 4)
    directional_pnl = (1.0 - cost_x) * 7.0   # YES wins: receive $1/share
    expected = round(bracket_pnl + directional_pnl, 4)

    assert summary["actual_pnl_usd"] == pytest.approx(expected, abs=1e-3), (
        f"Settlement PnL split wrong: expected {expected}, got {summary['actual_pnl_usd']}"
    )


def test_post_bracket_harvest_log_only_records_candidate_without_trade(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
        post_bracket_optimizer_log_only=True,
        post_bracket_harvest_time_remaining_seconds=60.0,
        post_bracket_harvest_loser_bid_max=0.10,
        post_bracket_harvest_winner_ask_min=0.90,
        post_bracket_harvest_min_target_margin_pct=0.00025,
        post_bracket_harvest_min_floor_target_usd=-2.0,
        post_bracket_harvest_max_sell_shares=1.0,
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    pos = executor.active_positions()[0]
    pos.phase = BracketPhase.BRACKET_COMPLETE
    pos.window_close_ts = 1_050.0
    pos.p1_price = pos.p1_fill_price = 0.55
    pos.p1_shares = 5.0
    pos.p1_sell_ready = True
    pos.p2_price = pos.p2_fill_price = 0.65
    pos.p2_shares = 5.0
    pos.p2_actual_filled_shares = 5.0
    pos.p2_remaining_shares = 5.0
    pos.p2_sell_ready = True
    pos.signal_asset_open = 84_000.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_000.0)

    asyncio.run(
        executor._maybe_run_post_bracket_optimizer(
            pos,
            yes_bid=0.08,
            no_bid=0.90,
            yes_ask=0.09,
            no_ask=0.92,
            asset_price=83_940.0,
        )
    )

    assert client.sell_calls == []
    assert pos.post_bracket_harvest_action == "LOG_ONLY_ELIGIBLE"


def test_post_bracket_harvest_sells_dying_leg_when_enabled(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-harvest",
        "status": "MATCHED",
        "filled_size": 1.0,
        "average_fill_price": 0.08,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
        post_bracket_optimizer_enabled=True,
        post_bracket_harvest_enabled=True,
        post_bracket_harvest_time_remaining_seconds=60.0,
        post_bracket_harvest_loser_bid_max=0.10,
        post_bracket_harvest_winner_ask_min=0.90,
        post_bracket_harvest_min_target_margin_pct=0.00025,
        post_bracket_harvest_min_floor_target_usd=-2.0,
        post_bracket_harvest_max_sell_shares=1.0,
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    pos = executor.active_positions()[0]
    pos.phase = BracketPhase.BRACKET_COMPLETE
    pos.window_close_ts = 1_050.0
    pos.p1_price = pos.p1_fill_price = 0.55
    pos.p1_shares = 5.0
    pos.p1_sell_ready = True
    pos.p2_price = pos.p2_fill_price = 0.65
    pos.p2_shares = 5.0
    pos.p2_actual_filled_shares = 5.0
    pos.p2_remaining_shares = 5.0
    pos.p2_sell_ready = True
    pos.signal_asset_open = 84_000.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_000.0)

    asyncio.run(
        executor._maybe_run_post_bracket_optimizer(
            pos,
            yes_bid=0.08,
            no_bid=0.90,
            yes_ask=0.09,
            no_ask=0.92,
            asset_price=83_940.0,
        )
    )

    assert client.sell_calls, "expected the optimizer to trim the dying YES leg"
    assert client.sell_calls[0]["token_id"] == "yes-1"
    assert pos.p1_shares == pytest.approx(4.0, abs=1e-6)
    assert pos.post_bracket_harvest_action == "SOLD_YES"
    assert pos.actual_pnl_usd < 0.0


def test_bracket_settlement_handles_post_bracket_trimmed_leg(tmp_path) -> None:
    from src.fees import taker_fee as _tf

    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    pos = executor.active_positions()[0]
    pos.phase = BracketPhase.BRACKET_COMPLETE
    pos.p1_price = pos.p1_fill_price = 0.55   # YES leg
    pos.p1_shares = 4.0                       # 1 YES already sold
    pos.p2_price = pos.p2_fill_price = 0.65   # NO leg
    pos.p2_shares = 5.0
    pos.p2_actual_filled_shares = 5.0
    pos.p2_remaining_shares = 5.0
    pos.actual_pnl_usd = -0.4839

    asyncio.run(executor.on_window_close(pos.window_ts, "BTC", yes_won=False))
    summary = executor.take_window_summary(pos.window_ts, "BTC")
    assert summary is not None

    yes_cost = 0.55 * (1.0 + _tf(0.55))
    no_cost = 0.65 * (1.0 + _tf(0.65))
    expected = round(-0.4839 + 5.0 * (1.0 - no_cost) + 4.0 * (-yes_cost), 4)
    assert summary["actual_pnl_usd"] == pytest.approx(expected, abs=1e-4)


# ── SAFE_Y_EMERGENCY_RESCUE tests ─────────────────────────────────────────────

def _make_safe_y_armed_pos(executor: BracketExecutor, entry: float = 0.54) -> BracketPosition:
    """Return a PHASE1_FILLED position where safe_y has already been reached."""
    asyncio.run(executor.on_signal(_signal_event()))
    pos = executor.active_positions()[0]
    pos.p1_fill_price = entry
    pos.p1_price = entry
    pos.p1_sell_ready = False                   # sells still locked
    pos.safe_opposite_price = 0.37              # safe_y reached (YES was at 0.63)
    pos.peak_momentum_price = 0.63              # peak at safe_y moment
    return pos


def test_safe_y_emergency_rescue_does_not_fire_when_flag_off(tmp_path) -> None:
    """Flag off (default) → no buy ever placed regardless of collapse depth."""
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        min_bracket_shares=1.0,
        safe_y_emergency_rescue_enabled=False,   # explicitly off
        safe_y_emergency_collapse_cents=0.12,
        safe_y_emergency_max_loss_per_share=0.20,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    pos = _make_safe_y_armed_pos(executor, entry=0.54)

    # Collapse 20c from peak — well above the 12c threshold
    asyncio.run(executor._check_safe_y_emergency_rescue(
        pos, yes_ask=0.43, no_ask=0.57, yes_bid=0.42, no_bid=0.56
    ))

    assert len(client.buy_calls) == 1, "only the original Phase 1 buy should exist"
    assert pos.phase == BracketPhase.PHASE1_FILLED


def test_safe_y_emergency_rescue_fires_on_violent_collapse_while_sells_locked(tmp_path) -> None:
    """Flag on + collapse ≥ 12c + sells locked + budget passes → buys opposite."""
    client = _DummyClient()
    # Configure buy to return a fill immediately
    client.next_buy_result = {
        "exchange_order_id": "emerg-1",
        "status": "MATCHED",
        "filled_size": 5.0,
        "average_fill_price": 0.57,
        "remaining_size": 0.0,
    }
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        min_bracket_shares=1.0,
        safe_y_emergency_rescue_enabled=True,
        safe_y_emergency_collapse_cents=0.12,
        safe_y_emergency_max_loss_per_share=0.20,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    pos = _make_safe_y_armed_pos(executor, entry=0.54)

    # YES at 0.50 = 13c collapse from peak 0.63 → triggers (≥ 0.12)
    # NO at 0.50: budget ceiling = (1.0 - 0.54) + 0.20 = 0.66 → 0.50 ≤ 0.66 → passes
    asyncio.run(executor._check_safe_y_emergency_rescue(
        pos, yes_ask=0.50, no_ask=0.50, yes_bid=0.49, no_bid=0.49
    ))

    # A buy for the opposite side (NO) must have been placed
    assert len(client.buy_calls) >= 2, "emergency rescue buy must fire"
    emergency_buy = client.buy_calls[-1]
    assert emergency_buy["token_id"] == "no-1"

    # Audit log must contain a SAFE_Y_EMERGENCY_RESCUE entry
    audit_path = tmp_path / "bracket_trades.jsonl"
    lines = [json.loads(l) for l in audit_path.read_text().splitlines() if l.strip()]
    emergency_entries = [l for l in lines if l.get("type") == "SAFE_Y_EMERGENCY_RESCUE"]
    assert len(emergency_entries) == 1, "must emit exactly one SAFE_Y_EMERGENCY_RESCUE audit entry"
    entry = emergency_entries[0]
    assert entry["safe_opposite_price"] == pytest.approx(0.37)
    assert entry["collapse_cents"] == pytest.approx(0.13, abs=0.01)


def test_safe_y_emergency_rescue_does_not_fire_when_sells_unlocked(tmp_path) -> None:
    """Gate expires once p1_sell_ready=True — no emergency buy even if collapse is severe."""
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        min_bracket_shares=1.0,
        safe_y_emergency_rescue_enabled=True,
        safe_y_emergency_collapse_cents=0.12,
        safe_y_emergency_max_loss_per_share=0.20,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    pos = _make_safe_y_armed_pos(executor, entry=0.54)
    pos.p1_sell_ready = True   # sells now available — gate must self-expire

    asyncio.run(executor._check_safe_y_emergency_rescue(
        pos, yes_ask=0.40, no_ask=0.60, yes_bid=0.39, no_bid=0.59
    ))

    assert len(client.buy_calls) == 1, "no emergency buy when sells are unlocked"


def test_safe_y_emergency_rescue_does_not_fire_when_collapse_insufficient(tmp_path) -> None:
    """Collapse below 12c threshold → must not fire."""
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        min_bracket_shares=1.0,
        safe_y_emergency_rescue_enabled=True,
        safe_y_emergency_collapse_cents=0.12,
        safe_y_emergency_max_loss_per_share=0.20,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    pos = _make_safe_y_armed_pos(executor, entry=0.54)

    # Peak 0.63, YES now 0.55 → collapse = 0.08c < 0.12 threshold
    asyncio.run(executor._check_safe_y_emergency_rescue(
        pos, yes_ask=0.55, no_ask=0.45, yes_bid=0.54, no_bid=0.44
    ))

    assert len(client.buy_calls) == 1, "no emergency buy when collapse is only 8c"


def test_safe_y_emergency_rescue_does_not_fire_when_safe_y_not_reached(tmp_path) -> None:
    """safe_opposite_price == 0 (Phase 0 still active) → must not fire."""
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        min_bracket_shares=1.0,
        safe_y_emergency_rescue_enabled=True,
        safe_y_emergency_collapse_cents=0.12,
        safe_y_emergency_max_loss_per_share=0.20,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.54
    pos.p1_sell_ready = False
    pos.safe_opposite_price = 0.0           # safe_y NOT reached
    pos.peak_momentum_price = 0.63

    asyncio.run(executor._check_safe_y_emergency_rescue(
        pos, yes_ask=0.50, no_ask=0.50, yes_bid=0.49, no_bid=0.49
    ))

    assert len(client.buy_calls) == 1, "no emergency buy when safe_y not yet reached"


def test_safe_y_emergency_rescue_does_not_fire_when_budget_exceeded(tmp_path) -> None:
    """Opposite too expensive (bracket > entry + max_loss) → must not fire."""
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        min_bracket_shares=1.0,
        safe_y_emergency_rescue_enabled=True,
        safe_y_emergency_collapse_cents=0.12,
        safe_y_emergency_max_loss_per_share=0.20,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    pos = _make_safe_y_armed_pos(executor, entry=0.54)

    # Budget ceiling = (1.0 - 0.54) + 0.20 = 0.66
    # NO ask = 0.70 → exceeds ceiling → must not fire
    asyncio.run(executor._check_safe_y_emergency_rescue(
        pos, yes_ask=0.30, no_ask=0.70, yes_bid=0.29, no_bid=0.69
    ))

    assert len(client.buy_calls) == 1, "no emergency buy when opposite exceeds budget ceiling"


# ── Runner profile hard-exit behavioral tests ─────────────────────────────────

def test_runner_profile_does_not_fire_final_30s_loss(tmp_path, monkeypatch) -> None:
    """
    Runner profile sets hard_exit_final_seconds=0.
    Even in the final window seconds with mark < entry, FINAL_30S_LOSS must NOT fire.
    The position should stay PHASE1_FILLED and settle naturally.
    """
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.45,
        hard_exit_final_seconds=0,          # runner profile value — disables FINAL_30S_LOSS
        hard_exit_min_sell_price=0.10,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.54
    pos.p1_price = 0.54
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    # Final 25 seconds of the window, mark below entry but above hard stop
    pos.window_close_ts = 1_025.0
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_000.5)

    asyncio.run(executor._check_hard_exit(
        pos, yes_ask=0.52, no_ask=0.48, yes_bid=0.51, no_bid=0.47
    ))

    # Position must still be alive — no FINAL_30S_LOSS with hard_exit_final_seconds=0
    assert pos.phase == BracketPhase.PHASE1_FILLED, \
        "runner profile must not fire FINAL_30S_LOSS when hard_exit_final_seconds=0"
    assert not pos.hard_exit_reason, \
        f"expected no hard exit reason, got {pos.hard_exit_reason!r}"


def test_runner_profile_proven_runner_gate_delays_hard_exit(tmp_path, monkeypatch) -> None:
    """
    proven_runner_hard_exit_enabled=True is inherited (KEPT ON by design).
    When a proven runner dips below the hard-stop floor, the exit should be
    deferred for confirm_seconds rather than firing immediately.
    This is PROTECTIVE: a momentary dip on a proven winner should not dump it.
    """
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.45,
        hard_exit_final_seconds=0,               # runner profile: FINAL_30S_LOSS disabled
        proven_runner_hard_exit_enabled=True,    # inherited from 5m — keep on
        proven_runner_hard_exit_confirm_seconds=8.0,
        proven_runner_hard_exit_catastrophic_stop=0.40,
        hard_exit_min_sell_price=0.10,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))

    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.54
    pos.p1_price = 0.54
    pos.p1_filled_at = 900.0
    pos.p1_sell_ready = True
    pos.safe_opposite_price = 0.37          # proven: safe_y was reached
    pos.peak_momentum_price = 0.64
    pos.window_close_ts = 1_300.0           # plenty of time remaining
    # Mark just below hard stop (0.45) but above catastrophic floor (0.40)
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_000.0)

    asyncio.run(executor._check_hard_exit(
        pos, yes_ask=0.44, no_ask=0.56, yes_bid=0.43, no_bid=0.55
    ))

    # First breach: confirmation timer started, position NOT yet exited
    assert pos.phase == BracketPhase.PHASE1_FILLED, \
        "proven runner must not exit immediately — confirmation window required"
    assert pos.proven_runner_hard_exit_breach_at == pytest.approx(1_000.0)

    # Still within confirm window (4s elapsed of 8s required)
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_004.0)
    asyncio.run(executor._check_hard_exit(
        pos, yes_ask=0.44, no_ask=0.56, yes_bid=0.43, no_bid=0.55
    ))
    assert pos.phase == BracketPhase.PHASE1_FILLED, \
        "proven runner must still be deferred within confirm window"

    # Catastrophic break (below 0.40) must fire immediately despite confirmation
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_005.0)
    asyncio.run(executor._check_hard_exit(
        pos, yes_ask=0.38, no_ask=0.62, yes_bid=0.37, no_bid=0.61
    ))
    assert pos.phase == BracketPhase.HARD_EXITED, \
        "catastrophic stop at 0.40 must fire immediately regardless of confirm window"

# ── Runner proof-line state machine tests ─────────────────────────────────────

def _runner_cfg(tmp_path, **overrides):
    """Minimal runner config with proof-line state machine enabled."""
    defaults = dict(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        runner_proof_threshold_cents=0.05,
        runner_peak_giveback_cents=0.0,
        runner_pre_proof_defense_cents=0.05,
        runner_stop_loss_cents=0.15,
        runner_stop_loss_grace_seconds=5.0,
        runner_stop_loss_resting_enabled=True,
        runner_stop_loss_resting_arm_cents=0.05,
        runner_stop_loss_resting_recovery_cents=0.07,
        runner_stop_loss_resting_max_wait_seconds=1.5,
        runner_catastrophic_giveback_enabled=True,
        runner_catastrophic_min_favorable_cents=0.12,
        runner_catastrophic_giveback_cents=0.10,
        runner_catastrophic_proof_buffer_cents=0.0,
        runner_phase2_markers_enabled=False,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    defaults.update(overrides)
    return CryptoDirectionConfig(**defaults)


def _runner_pos(executor, *, entry=0.55, sell_ready=True):
    """Return a PHASE1_FILLED position ready for runner state machine testing."""
    asyncio.run(executor.on_signal(_signal_event()))
    pos = executor.active_positions()[0]
    pos.p1_fill_price = entry
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = sell_ready
    pos.window_close_ts = 2_000.0
    pos.p2_token_id = "no-token-1"
    return pos


def test_runner_pre_proof_defense_fires_when_sells_unlocked(tmp_path, monkeypatch) -> None:
    """Pre-proof dynamic stop: mark drops to entry-0.15 after grace → HARD_EXITED."""
    client = _DummyClient()
    cfg = _runner_cfg(tmp_path)
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.55, sell_ready=True)
    client.buy_calls.clear(); client.sell_calls.clear()

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_006.0)
    # mark = 0.399 ≤ entry(0.55) - 0.15 = 0.40 → dynamic stop fires after 5s grace
    asyncio.run(executor._check_runner_state_machine(
        pos, yes_bid=0.399, no_bid=0.601, yes_ask=0.402, no_ask=0.603
    ))

    assert pos.runner_sos_triggered, "runner_sos_triggered must be set"
    assert not pos.runner_proved, "trade must not be proved before reaching proof line"
    # With sells ready, SOS routes to hard exit
    assert pos.phase == BracketPhase.HARD_EXITED or pos.hard_exit_reason, \
        "pre-proof SOS with sells unlocked must trigger hard exit"


def test_runner_small_fallback_position_skips_resting_stop_path(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = _runner_cfg(
        tmp_path,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_liquidity_fallback_shares=3.0,
        min_bracket_shares=3.0,
        runner_stop_loss_resting_min_shares=5.0,
    )
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.55, sell_ready=True)
    pos.p1_initial_shares = 3.0
    pos.p1_shares = 3.0
    client.buy_calls.clear()
    client.sell_calls.clear()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-fallback-3",
        "status": "MATCHED",
        "filled_size": 3.0,
        "average_fill_price": 0.40,
        "remaining_size": 0.0,
    }

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_006.0)
    asyncio.run(executor._check_runner_state_machine(
        pos, yes_bid=0.399, no_bid=0.601, yes_ask=0.402, no_ask=0.603
    ))

    assert pos.stop_loss_resting_order_id == ""
    assert all(call["entry_style"] != "GTC" for call in client.sell_calls)
    assert client.sell_calls, "3-share fallback positions should still exit via synthetic sell path"


def test_runner_pre_proof_defense_attempts_sell_even_when_sells_locked(tmp_path, monkeypatch) -> None:
    """Pre-proof dynamic stop: sells locked still means sell-first, never bracket."""
    client = _DummyClient()
    cfg = _runner_cfg(tmp_path)
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.55, sell_ready=False)
    client.buy_calls.clear(); client.sell_calls.clear()

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_006.0)
    # mark = 0.399 → dynamic stop fires; runner always attempts sell, never brackets
    asyncio.run(executor._check_runner_state_machine(
        pos, yes_bid=0.399, no_bid=0.601, yes_ask=0.402, no_ask=0.603
    ))

    # Sell should be attempted — DummyClient returns MATCHED so it completes
    assert client.sell_calls, "runner SOS must attempt sell regardless of p1_sell_ready flag"
    assert not client.buy_calls, "runner must never bracket — no buy calls allowed"
    assert not pos.settlement_hedge_triggered, "runner must never trigger settlement hedge"
    # After confirmed sell fill, runner_sos_triggered is set
    assert pos.runner_sos_triggered, "runner_sos_triggered must be set after confirmed sell"


def test_runner_proved_pullback_does_not_trigger_exit(tmp_path, monkeypatch) -> None:
    """Proved runner should not exit just because it pulled back below the proof line."""
    client = _DummyClient()
    cfg = _runner_cfg(tmp_path)
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.55, sell_ready=True)
    client.buy_calls.clear(); client.sell_calls.clear()

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    # First tick: mark at 0.61 → above proof line (0.55 + 0.05 = 0.60) → proved
    asyncio.run(executor._check_runner_state_machine(
        pos, yes_bid=0.61, no_bid=0.39, yes_ask=0.62, no_ask=0.40
    ))
    assert pos.runner_proved, "mark 0.61 >= proof line 0.60 must mark trade as proved"
    assert not pos.runner_sos_triggered, "no SOS yet — mark is above proof line"

    # Second tick: mark drops below proof line, but runner should keep holding
    # until it becomes an actual loser or hits the hard backstop.
    asyncio.run(executor._check_runner_state_machine(
        pos, yes_bid=0.59, no_bid=0.41, yes_ask=0.60, no_ask=0.42
    ))
    assert not pos.runner_sos_triggered, "proof-line pullback must not fire SOS for the runner"


def test_runner_peak_giveback_is_ignored_for_runner(tmp_path, monkeypatch) -> None:
    """A proved runner should ignore peak giveback and only exit on real loss-side SOS."""
    client = _DummyClient()
    cfg = _runner_cfg(tmp_path)
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.56, sell_ready=True)
    pos.runner_proved = True
    pos.runner_proof_price = 0.61
    pos.peak_momentum_price = 0.70
    client.buy_calls.clear(); client.sell_calls.clear()

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    # Even with a large peak in hand, the runner should not sell a profitable
    # pullback just because it gave back from the peak.
    asyncio.run(executor._check_runner_state_machine(
        pos, yes_bid=0.66, no_bid=0.34, yes_ask=0.67, no_ask=0.35
    ))
    assert not pos.runner_sos_triggered, "peak giveback must not trigger an exit for the runner"


def test_runner_catastrophic_giveback_fires_only_after_large_round_trip(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = _runner_cfg(tmp_path)
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.55, sell_ready=True)
    pos.runner_proved = True
    pos.runner_proof_price = 0.60
    pos.peak_momentum_price = 0.72
    client.buy_calls.clear(); client.sell_calls.clear()

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_runner_state_machine(
        pos, yes_bid=0.60, no_bid=0.40, yes_ask=0.61, no_ask=0.41
    ))

    assert pos.runner_sos_triggered, "catastrophic giveback should fire once a large winner fully round-trips to proof"
    assert pos.runner_sos_reason == "CATASTROPHIC_GIVEBACK_SOS"


def test_runner_catastrophic_giveback_does_not_clip_normal_runner(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = _runner_cfg(tmp_path)
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.55, sell_ready=True)
    pos.runner_proved = True
    pos.runner_proof_price = 0.60
    pos.peak_momentum_price = 0.66
    client.buy_calls.clear(); client.sell_calls.clear()

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    asyncio.run(executor._check_runner_state_machine(
        pos, yes_bid=0.60, no_bid=0.40, yes_ask=0.61, no_ask=0.41
    ))

    assert not pos.runner_sos_triggered, "ordinary proof-area pullbacks must still be ignored by the runner"


def test_sweep_book_sell_retries_with_reported_balance(tmp_path) -> None:
    client = _DummyClient()
    client.next_sell_errors = [
        "Real live order placement failed: signature_type=1:py_clob_client.exceptions.PolyApiException:"
        "PolyApiException[status_code=400, error_message={'error': 'not enough balance / allowance: "
        "the balance is not enough -> balance: 3100000, order amount: 3150000'}]"
    ]
    client.next_sell_result = {
        "exchange_order_id": "test-sell-balance-adjust",
        "status": "MATCHED",
        "filled_size": 3.1,
        "average_fill_price": 0.58,
        "remaining_size": 0.0,
    }
    cfg = _runner_cfg(tmp_path)
    executor = BracketExecutor(cfg, client)

    filled, fill_price, remaining = asyncio.run(
        executor._sweep_book_sell(
            token_id="yes-1",
            shares=3.15,
            position_id="balance-adjust-test",
            asset="BTC",
            client_order_id_prefix="balance-adjust-test",
            dust_shares=0.01,
            fallback_floor=0.40,
        )
    )

    assert filled == pytest.approx(3.1, abs=1e-6)
    assert fill_price == pytest.approx(0.58, abs=1e-6)
    assert remaining == pytest.approx(0.0, abs=1e-6)
    assert len(client.sell_calls) == 2
    assert client.sell_calls[0]["size"] == pytest.approx(3.15, abs=1e-6)
    assert client.sell_calls[1]["size"] == pytest.approx(3.1, abs=1e-6)


def test_runner_dynamic_stop_sos_fires_regardless_of_proof(tmp_path, monkeypatch) -> None:
    """Dynamic stop at entry-0.15 fires even when runner is proved."""
    client = _DummyClient()
    cfg = _runner_cfg(tmp_path)
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.55, sell_ready=True)
    # Force proved state
    pos.runner_proved = True
    pos.runner_proof_price = 0.60
    client.buy_calls.clear(); client.sell_calls.clear()

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_006.0)
    # mark exactly at dynamic stop 0.40 → DYNAMIC_STOP_SOS
    asyncio.run(executor._check_runner_state_machine(
        pos, yes_bid=0.40, no_bid=0.60, yes_ask=0.41, no_ask=0.61
    ))
    assert pos.runner_sos_triggered, "dynamic stop at entry-0.15 must fire SOS on proved runner"


def test_runner_arms_resting_stop_sell_near_dynamic_stop(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-runner-resting",
        "status": "LIVE",
        "filled_size": 0.0,
        "average_fill_price": 0.0,
        "remaining_size": 3.0,
    }
    cfg = _runner_cfg(tmp_path)
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.55, sell_ready=True)
    pos.p1_shares = 3.0
    client.buy_calls.clear(); client.sell_calls.clear()

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_006.0)
    # entry 0.55 -> stop 0.40, arm at 0.45. Mark 0.45 should post a resting GTC sell at 0.40.
    asyncio.run(executor._check_runner_state_machine(
        pos, yes_bid=0.45, no_bid=0.55, yes_ask=0.46, no_ask=0.56
    ))

    assert pos.stop_loss_resting_order_id == "test-sell-runner-resting"
    assert pos.stop_loss_resting_price == pytest.approx(0.40, abs=1e-6)
    assert client.sell_calls[0]["entry_style"] == "GTC"
    assert client.sell_calls[0]["price"] == pytest.approx(0.40, abs=1e-6)
    assert client.sell_calls[0]["refresh_allowance"] is False
    assert not pos.runner_sos_triggered


def test_runner_resting_stop_cancels_on_recovery(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-runner-resting",
        "status": "LIVE",
        "filled_size": 0.0,
        "average_fill_price": 0.0,
        "remaining_size": 3.0,
    }
    cfg = _runner_cfg(tmp_path)
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.55, sell_ready=True)
    pos.p1_shares = 3.0
    client.buy_calls.clear(); client.sell_calls.clear()

    now = [1_006.0]
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: now[0])

    asyncio.run(executor._check_runner_state_machine(
        pos, yes_bid=0.45, no_bid=0.55, yes_ask=0.46, no_ask=0.56
    ))
    assert pos.stop_loss_resting_order_id == "test-sell-runner-resting"

    # Recovery above stop + 0.07 = 0.47 should cancel the resting order.
    now[0] = 1_007.0
    asyncio.run(executor._check_runner_state_machine(
        pos, yes_bid=0.47, no_bid=0.53, yes_ask=0.48, no_ask=0.54
    ))

    assert pos.stop_loss_resting_order_id == ""
    assert client.cancelled_order_ids == ["test-sell-runner-resting"]
    assert pos.phase == BracketPhase.PHASE1_FILLED


def test_runner_resting_stop_retries_with_reported_balance(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_sell_errors = [
        "Real live order placement failed: signature_type=1:py_clob_client.exceptions.PolyApiException:"
        "PolyApiException[status_code=400, error_message={'error': 'not enough balance / allowance: "
        "the balance is not enough -> balance: 2946350, order amount: 3000000'}]"
    ]
    client.next_sell_result = {
        "exchange_order_id": "test-sell-runner-resting-adjusted",
        "status": "LIVE",
        "filled_size": 0.0,
        "average_fill_price": 0.0,
        "remaining_size": 2.94585,
    }
    cfg = _runner_cfg(tmp_path)
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.54, sell_ready=True)
    pos.p1_shares = 3.0
    client.buy_calls.clear(); client.sell_calls.clear()

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_006.0)

    asyncio.run(executor._check_runner_state_machine(
        pos, yes_bid=0.44, no_bid=0.56, yes_ask=0.45, no_ask=0.57
    ))

    assert pos.stop_loss_resting_order_id == "test-sell-runner-resting-adjusted"
    assert len(client.sell_calls) == 2
    assert client.sell_calls[0]["size"] == pytest.approx(3.0, abs=1e-6)
    assert client.sell_calls[1]["size"] == pytest.approx(2.94585, abs=1e-6)
    assert client.sell_calls[1]["entry_style"] == "GTC"
    assert client.sell_calls[1]["price"] == pytest.approx(0.39, abs=1e-6)
    assert client.sell_calls[0]["refresh_allowance"] is False
    assert client.sell_calls[1]["refresh_allowance"] is False


def test_runner_resting_stop_escalates_to_sweep_after_wait(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-runner-resting",
        "status": "LIVE",
        "filled_size": 0.0,
        "average_fill_price": 0.0,
        "remaining_size": 3.0,
    }
    cfg = _runner_cfg(tmp_path)
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.55, sell_ready=True)
    pos.p1_shares = 3.0
    client.buy_calls.clear(); client.sell_calls.clear()

    async def _fake_sweep_book_sell(**kwargs):
        return 3.0, 0.39, 0.0

    monkeypatch.setattr(executor, "_sweep_book_sell", _fake_sweep_book_sell)
    now = [1_006.0]
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: now[0])

    asyncio.run(executor._check_runner_state_machine(
        pos, yes_bid=0.45, no_bid=0.55, yes_ask=0.46, no_ask=0.56
    ))
    assert pos.stop_loss_resting_order_id == "test-sell-runner-resting"

    # After the stop is fully breached and the resting order has been live >1.5s,
    # the runner should cancel the GTC order and escalate into the aggressive sell path.
    now[0] = 1_008.0
    asyncio.run(executor._check_runner_state_machine(
        pos, yes_bid=0.39, no_bid=0.61, yes_ask=0.40, no_ask=0.62
    ))

    assert "test-sell-runner-resting" in client.cancelled_order_ids
    assert pos.runner_sos_triggered
    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.hard_exit_reason.startswith("RUNNER_SELL_MATCHED@")


def test_runner_sell_uses_exchange_filled_shares_not_raw_taking_amount(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    client.next_sell_result = {
        "exchange_order_id": "test-sell-runner-taking",
        "status": "MATCHED",
        "filled_size": 5.0,
        "average_fill_price": 0.38,
        "remaining_size": 0.0,
        "raw": {
            "takingAmount": "1900000",
            "price": 0.38,
        },
    }
    cfg = _runner_cfg(tmp_path)
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.49, sell_ready=True)
    pos.p1_price = pos.p1_fill_price = 0.49
    pos.p1_shares = 5.0
    client.buy_calls.clear(); client.sell_calls.clear()

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_006.0)
    asyncio.run(executor._runner_sos_buy_opposite(
        pos, 0.38, 0.62, 0.39, 0.63, reason="DYNAMIC_STOP_SOS"
    ))

    assert pos.phase == BracketPhase.HARD_EXITED
    assert pos.runner_sos_triggered
    assert pos.hard_exit_fill_price == pytest.approx(0.38, abs=1e-6)
    assert pos.hard_exit_filled_shares == pytest.approx(5.0, abs=1e-6)
    assert pos.p1_shares == 0.0


def test_runner_sos_one_shot_guard(tmp_path, monkeypatch) -> None:
    """runner_sos_triggered is a one-shot guard — second call is a no-op."""
    client = _DummyClient()
    cfg = _runner_cfg(tmp_path)
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.55, sell_ready=True)
    client.buy_calls.clear(); client.sell_calls.clear()

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)

    # Fire SOS once
    asyncio.run(executor._runner_sos_buy_opposite(
        pos, 0.499, 0.501, 0.502, 0.503, reason="PRE_PROOF_DEFENSE"
    ))
    first_sell_count = len(client.sell_calls)

    # Call again — must be a no-op
    asyncio.run(executor._runner_sos_buy_opposite(
        pos, 0.499, 0.501, 0.502, 0.503, reason="PRE_PROOF_DEFENSE"
    ))
    assert len(client.sell_calls) == first_sell_count, \
        "second SOS call must not add more sell attempts"


def test_runner_sos_keeps_retrying_after_repeated_no_fill(tmp_path, monkeypatch) -> None:
    """Runner SOS should keep retrying instead of declaring the position unexitable."""
    client = _DummyClient()
    cfg = _runner_cfg(tmp_path)
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.55, sell_ready=True)
    client.buy_calls.clear(); client.sell_calls.clear()

    async def _always_miss(**kwargs):
        return 0.0, 0.0, kwargs["shares"]

    monkeypatch.setattr(executor, "_sweep_book_sell", _always_miss)

    times = iter([1_050.0, 1_050.3, 1_050.6, 1_050.9, 1_051.2, 1_051.5, 1_051.8, 1_052.1])
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: next(times))

    for _ in range(4):
        asyncio.run(executor._runner_sos_buy_opposite(
            pos, 0.49, 0.51, 0.50, 0.52, reason="DYNAMIC_STOP_SOS"
        ))

    assert pos.runner_sos_sell_attempts >= 4, "runner SOS should keep retrying across ticks"
    assert not pos.runner_sos_triggered, "runner must not mark unexitable and stop retrying"


def test_runner_dynamic_stop_grace_defers_first_five_seconds(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = _runner_cfg(tmp_path)
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.55, sell_ready=False)
    client.buy_calls.clear(); client.sell_calls.clear()

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_003.0)
    asyncio.run(executor._check_runner_state_machine(
        pos, yes_bid=0.469, no_bid=0.531, yes_ask=0.472, no_ask=0.533
    ))

    assert not client.sell_calls, "runner dynamic stop should honor the 5s spread grace"
    assert not client.buy_calls, "runner must never buy the opposite side during grace"
    assert not pos.runner_sos_triggered


def test_runner_does_not_flip_sell_ready_from_120s_timer(tmp_path) -> None:
    client = _DummyClient()
    cfg = _runner_cfg(tmp_path)
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.55, sell_ready=False)

    executor._update_post_fill_sell_readiness(pos, 1_130.0)

    assert pos.p1_sell_ready is False, \
        "runner p1_sell_ready must not be sourced from the legacy 120s timer"
    assert pos.p1_sell_ready_secs == 0.0


def test_runner_phase0_early_hedge_is_disabled(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = _runner_cfg(tmp_path, phase0_early_hedge_enabled=True)
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.55, sell_ready=False)
    client.buy_calls.clear(); client.sell_calls.clear()

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_006.0)
    asyncio.run(executor._check_phase0_early_hedge(
        pos, yes_ask=0.46, no_ask=0.54, yes_bid=0.45, no_bid=0.53
    ))

    assert not client.buy_calls, "runner phase0 early hedge must never buy the opposite side"
    assert pos.phase == BracketPhase.PHASE1_FILLED


def test_runner_rescue_bracket_is_disabled(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = _runner_cfg(tmp_path, rescue_trigger_drop_cents=0.20, rescue_confirm_seconds=0.0)
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.55, sell_ready=False)
    client.buy_calls.clear(); client.sell_calls.clear()

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_020.0)
    asyncio.run(executor._check_rescue_bracket(
        pos, yes_ask=0.34, no_ask=0.66, yes_bid=0.33, no_bid=0.65
    ))

    assert not client.buy_calls, "runner rescue bracket must be fully disabled"
    assert pos.phase == BracketPhase.PHASE1_FILLED


def test_non_runner_still_flips_sell_ready_from_120s_timer(tmp_path) -> None:
    client = _DummyClient()
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        min_bracket_shares=1.0,
        hard_exit_stop_price=0.50,
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    pos = executor.active_positions()[0]
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = False

    executor._update_post_fill_sell_readiness(pos, 1_130.0)

    assert pos.p1_sell_ready is True
    assert pos.p1_sell_ready_secs == pytest.approx(130.0, abs=1e-6)


def test_runner_hard_exit_never_routes_to_settlement_hedge(tmp_path, monkeypatch) -> None:
    client = _DummyClient()
    cfg = _runner_cfg(tmp_path)
    executor = BracketExecutor(cfg, client)
    pos = _runner_pos(executor, entry=0.55, sell_ready=False)

    async def _boom(*args, **kwargs):
        raise AssertionError("runner must not route into settlement hedge")

    monkeypatch.setattr(executor, "_check_settlement_hedge", _boom)
    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_020.0)

    asyncio.run(executor._check_hard_exit(
        pos, yes_ask=0.46, no_ask=0.54, yes_bid=0.45, no_bid=0.53
    ))

    assert pos.phase == BracketPhase.PHASE1_FILLED


def test_old_profile_runner_state_machine_never_runs(tmp_path, monkeypatch) -> None:
    """Old polymarket_btc_5m profile: runner_proof_threshold_cents=0 disables state machine."""
    client = _DummyClient()
    # Old profile config — no runner keys set
    cfg = CryptoDirectionConfig(
        execute_enabled=True,
        phase1_shares=5.0,
        confidence_shares_low=5.0,
        confidence_shares_mid=5.0,
        confidence_shares_high=5.0,
        phase1_max_chase_cents=0.0,
        min_bracket_shares=1.0,
        # runner_proof_threshold_cents defaults to 0.0 — state machine disabled
        bracket_audit_log_path=str(tmp_path / "bracket_trades.jsonl"),
    )
    executor = BracketExecutor(cfg, client)
    asyncio.run(executor.on_signal(_signal_event()))
    pos = executor.active_positions()[0]
    pos.p1_fill_price = 0.55
    pos.p1_filled_at = 1_000.0
    pos.p1_sell_ready = True
    pos.window_close_ts = 2_000.0

    monkeypatch.setattr("src.bracket_executor.time.time", lambda: 1_050.0)
    asyncio.run(executor._check_runner_state_machine(
        pos, yes_bid=0.499, no_bid=0.501, yes_ask=0.502, no_ask=0.503
    ))

    assert not pos.runner_sos_triggered, \
        "old profile with proof_threshold=0 must never trigger runner SOS"
    assert not pos.runner_proved, "runner_proved must stay False for old profile"
    assert pos.phase == BracketPhase.PHASE1_FILLED, \
        "position phase must be unchanged for old profile"
