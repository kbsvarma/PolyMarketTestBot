from __future__ import annotations

import asyncio

from src.models import OrderbookLevel, OrderbookSnapshot
from src.shadow_execution_client import ShadowExecutionClient


class _BookClient:
    def __init__(self, asks: list[tuple[float, float]], bids: list[tuple[float, float]]) -> None:
        self._snapshot = OrderbookSnapshot(
            token_id="token-1",
            asks=[OrderbookLevel(price=p, size=s) for p, s in asks],
            bids=[OrderbookLevel(price=p, size=s) for p, s in bids],
        )

    async def get_orderbook(self, token_id: str) -> OrderbookSnapshot:
        return self._snapshot


def test_shadow_follow_taker_buy_matches_when_book_has_size() -> None:
    client = ShadowExecutionClient(
        _BookClient(
            asks=[(0.58, 6.0), (0.59, 5.0)],
            bids=[(0.57, 10.0)],
        )
    )

    result = asyncio.run(
        client.place_buy_order(
            token_id="token-1",
            price=0.59,
            size=10.0,
            entry_style="FOLLOW_TAKER",
            client_order_id="buy-1",
        )
    )

    assert result["status"] == "MATCHED"
    assert result["filled_size"] == 10.0
    assert result["average_fill_price"] > 0.58


def test_shadow_follow_taker_buy_cancels_when_book_is_too_thin() -> None:
    client = ShadowExecutionClient(
        _BookClient(
            asks=[(0.58, 3.0), (0.59, 2.0)],
            bids=[(0.57, 10.0)],
        )
    )

    result = asyncio.run(
        client.place_buy_order(
            token_id="token-1",
            price=0.59,
            size=10.0,
            entry_style="FOLLOW_TAKER",
            client_order_id="buy-2",
        )
    )

    assert result["status"] == "CANCELLED"
    assert result["filled_size"] == 0.0
    assert result["raw"]["miss_reason"] == "insufficient_marketable_depth"


def test_shadow_passive_gtc_buy_fills_when_ask_crosses_resting_price() -> None:
    """GTC resting BUY order fills when the ask drops to/below the resting price."""
    client = ShadowExecutionClient(
        _BookClient(
            asks=[(0.38, 10.0), (0.39, 5.0)],  # best ask 0.38 <= resting 0.40
            bids=[(0.60, 10.0)],
        )
    )

    # Place passive (non-FOK) order
    place_result = asyncio.run(
        client.place_order(
            token_id="token-1",
            price=0.40,
            size=10.0,
            side="BUY",
            entry_style="GTC",
        )
    )
    order_id = place_result["exchange_order_id"]
    assert place_result["status"] == "LIVE"

    # Poll status — ask (0.38) is below resting (0.40) → should fill
    status_result = asyncio.run(client.get_order_status(order_id))
    assert status_result["status"] == "MATCHED"
    assert status_result["filled_size"] == 10.0
    assert status_result["average_fill_price"] == 0.38
    assert status_result["raw"]["reason"] == "PASSIVE_LIMIT_SIMULATED_FILL"


def test_shadow_passive_gtc_buy_stays_live_when_ask_above_resting_price() -> None:
    """GTC resting BUY order stays LIVE when the ask is above the resting price."""
    client = ShadowExecutionClient(
        _BookClient(
            asks=[(0.45, 10.0)],  # best ask 0.45 > resting 0.40
            bids=[(0.35, 10.0)],
        )
    )

    place_result = asyncio.run(
        client.place_order(
            token_id="token-1",
            price=0.40,
            size=10.0,
            side="BUY",
            entry_style="GTC",
        )
    )
    order_id = place_result["exchange_order_id"]

    # Price hasn't crossed — should remain LIVE
    status_result = asyncio.run(client.get_order_status(order_id))
    assert status_result["status"] == "LIVE"
    assert status_result["filled_size"] == 0.0


def test_shadow_passive_gtc_buy_once_matched_stays_matched() -> None:
    """After a GTC order fills, subsequent polls return MATCHED without re-fetching."""
    client = ShadowExecutionClient(
        _BookClient(
            asks=[(0.38, 10.0)],
            bids=[(0.60, 10.0)],
        )
    )

    place_result = asyncio.run(
        client.place_order(
            token_id="token-1",
            price=0.40,
            size=10.0,
            side="BUY",
            entry_style="GTC",
        )
    )
    order_id = place_result["exchange_order_id"]

    asyncio.run(client.get_order_status(order_id))  # fills here
    status_result2 = asyncio.run(client.get_order_status(order_id))  # should still be MATCHED
    assert status_result2["status"] == "MATCHED"


def test_shadow_follow_taker_buy_reports_best_price_outside_limit() -> None:
    client = ShadowExecutionClient(
        _BookClient(
            asks=[(0.61, 20.0), (0.62, 20.0)],
            bids=[(0.57, 10.0)],
        )
    )

    result = asyncio.run(
        client.place_buy_order(
            token_id="token-1",
            price=0.60,
            size=10.0,
            entry_style="FOLLOW_TAKER",
            client_order_id="buy-3",
        )
    )

    assert result["status"] == "CANCELLED"
    assert result["filled_size"] == 0.0
    assert result["raw"]["best_book_price"] == 0.61
    assert result["raw"]["miss_reason"] == "best_price_above_limit"
