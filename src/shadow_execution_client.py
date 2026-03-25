from __future__ import annotations

import itertools
from typing import Any


class ShadowExecutionClient:
    """
    Dry-run order transport for the crypto bracket strategy.

    This class mirrors the small subset of the Polymarket client API that the
    BracketExecutor uses, but it never touches the wallet. Instead, every
    order is evaluated against a fresh orderbook snapshot at submission time
    (FOK orders) or at each polling tick (GTC passive resting orders).

    FOK simulation:
      "Could this order have crossed the book and filled right now?"

    GTC/passive simulation:
      On every get_order_status() poll, fetch the live orderbook and check
      whether the current best price has crossed the resting limit price.
      If yes, sweep available marketable depth and simulate the fill exactly
      as the exchange would.  This ensures shadow mode is faithful to live
      mode for the Phase 2 resting bracket leg.
    """

    execution_mode = "shadow"

    def __init__(self, market_client: Any) -> None:
        self._client = market_client
        self._seq = itertools.count(1)
        self._orders: dict[str, dict[str, Any]] = {}

    async def place_buy_order(
        self,
        token_id: str,
        price: float,
        size: float,
        entry_style: str,
        client_order_id: str | None = None,
    ) -> dict[str, Any]:
        return await self.place_order(
            token_id=token_id,
            price=price,
            size=size,
            side="BUY",
            entry_style=entry_style,
            client_order_id=client_order_id,
        )

    async def place_sell_order(
        self,
        token_id: str,
        price: float,
        size: float,
        entry_style: str,
        client_order_id: str | None = None,
    ) -> dict[str, Any]:
        return await self.place_order(
            token_id=token_id,
            price=price,
            size=size,
            side="SELL",
            entry_style=entry_style,
            client_order_id=client_order_id,
        )

    async def place_order(
        self,
        token_id: str,
        price: float,
        size: float,
        side: str,
        entry_style: str,
        client_order_id: str | None = None,
    ) -> dict[str, Any]:
        order_id = f"shadow-{next(self._seq)}"
        if entry_style in {"FOLLOW_TAKER", "FOLLOW_TAKER_PARTIAL"}:
            payload = await self._simulate_fok_order(
                token_id=token_id,
                price=price,
                size=size,
                side=side,
                allow_partial=entry_style == "FOLLOW_TAKER_PARTIAL",
                order_id=order_id,
                client_order_id=client_order_id,
            )
        else:
            # Passive GTC / resting limit order.  Status starts as LIVE;
            # get_order_status() will simulate fills by checking the live
            # orderbook on each poll tick (see _check_passive_fill).
            payload = {
                "exchange_order_id": order_id,
                "status": "LIVE",
                "filled_size": 0.0,
                "average_fill_price": 0.0,
                "remaining_size": float(size),
                "client_order_id": client_order_id or "",
                "price": float(price),
                "size": float(size),
                "side": side,
                "token_id": token_id,
                "raw": {
                    "mode": "shadow",
                    "reason": "PASSIVE_LIMIT_PENDING",
                },
            }
        self._orders[order_id] = dict(payload)
        return payload

    async def _simulate_fok_order(
        self,
        *,
        token_id: str,
        price: float,
        size: float,
        side: str,
        allow_partial: bool,
        order_id: str,
        client_order_id: str | None,
    ) -> dict[str, Any]:
        orderbook = await self._client.get_orderbook(token_id)
        levels = orderbook.asks if side == "BUY" else orderbook.bids
        best_book_price = float(levels[0].price) if levels else 0.0

        remaining = float(size)
        spent = 0.0
        filled = 0.0
        marketable_depth = 0.0

        for level in levels:
            level_price = float(level.price)
            level_size = float(level.size)
            marketable = level_price <= price if side == "BUY" else level_price >= price
            if not marketable:
                break
            marketable_depth += level_size
            take = min(remaining, level_size)
            if take <= 0:
                continue
            spent += take * level_price
            filled += take
            remaining -= take
            if remaining <= 1e-9:
                break

        matched = remaining <= 1e-9
        average_fill_price = (spent / filled) if filled > 0 else 0.0
        if matched or (allow_partial and filled > 0):
            miss_reason = ""
        elif not levels:
            miss_reason = "no_book"
        elif best_book_price <= 0:
            miss_reason = "no_book"
        elif side == "BUY" and best_book_price > price:
            miss_reason = "best_price_above_limit"
        elif side == "SELL" and best_book_price < price:
            miss_reason = "best_price_below_limit"
        else:
            miss_reason = "insufficient_marketable_depth"

        return {
            "exchange_order_id": order_id,
            "status": "MATCHED" if matched else "PARTIAL" if (allow_partial and filled > 0) else "CANCELLED",
            "filled_size": round(filled if (matched or allow_partial) else 0.0, 6),
            "average_fill_price": round(average_fill_price if (matched or (allow_partial and filled > 0)) else 0.0, 6),
            "remaining_size": round(max(float(size) - filled, 0.0) if (allow_partial and filled > 0) else (0.0 if matched else float(size)), 6),
            "client_order_id": client_order_id or "",
            "price": float(price),
            "size": float(size),
            "side": side,
            "token_id": token_id,
            "raw": {
                "mode": "shadow",
                "requested_price": float(price),
                "requested_size": float(size),
                "filled_size": round(filled if matched else 0.0, 6),
                "average_fill_price": round(average_fill_price if matched else 0.0, 6),
                "best_book_price": round(best_book_price, 6),
                "marketable_depth": round(marketable_depth, 6),
                "miss_reason": miss_reason,
            },
        }

    async def _check_passive_fill(self, order: dict[str, Any]) -> None:
        """
        Simulate a GTC resting order fill against the current live orderbook.

        Called every tick from get_order_status() while the order is LIVE.
        A BUY order fills when the best ask drops to/below the resting price.
        A SELL order fills when the best bid rises to/above the resting price.
        Sweeps all marketable depth, matching live exchange behaviour.
        Updates the order dict in-place on fill.
        """
        token_id = order.get("token_id")
        resting_price = float(order.get("price") or 0.0)
        size = float(order.get("size") or 0.0)
        side = order.get("side", "BUY")

        if not token_id or resting_price <= 0 or size <= 0:
            return

        try:
            orderbook = await self._client.get_orderbook(token_id)
        except Exception:
            return  # can't fetch book — leave LIVE, retry next tick

        if side == "BUY":
            levels = orderbook.asks
            def marketable(lp: float) -> bool:
                return lp <= resting_price
        else:
            levels = orderbook.bids
            def marketable(lp: float) -> bool:
                return lp >= resting_price

        if not levels:
            return

        best_price = float(levels[0].price)
        if not marketable(best_price):
            return  # price hasn't crossed the resting level yet

        # Sweep marketable depth
        remaining = size
        spent = 0.0
        filled = 0.0
        for level in levels:
            level_price = float(level.price)
            level_size = float(level.size)
            if not marketable(level_price):
                break
            take = min(remaining, level_size)
            if take <= 0:
                continue
            spent += take * level_price
            filled += take
            remaining -= take
            if remaining <= 1e-9:
                break

        if filled <= 0:
            return

        matched = remaining <= 1e-9
        avg_price = spent / filled if filled > 0 else resting_price

        order["status"] = "MATCHED" if matched else "PARTIAL"
        order["filled_size"] = round(filled, 6)
        order["average_fill_price"] = round(avg_price, 6)
        order["remaining_size"] = round(max(size - filled, 0.0), 6)
        order["raw"] = {
            "mode": "shadow",
            "reason": "PASSIVE_LIMIT_SIMULATED_FILL",
            "resting_price": round(resting_price, 6),
            "fill_price": round(avg_price, 6),
            "fill_size": round(filled, 6),
            "matched": matched,
        }

    async def get_order_status(self, exchange_order_id: str) -> dict[str, Any]:
        order = self._orders.get(exchange_order_id)
        if order is None:
            raise RuntimeError(f"Unknown shadow order: {exchange_order_id}")
        # For passive GTC orders still LIVE, check live orderbook for fill.
        if order.get("status") == "LIVE":
            await self._check_passive_fill(order)
        return dict(order)

    async def get_orderbook(self, token_id: str):
        return await self._client.get_orderbook(token_id)

    async def cancel_order(self, order_id: str) -> dict[str, Any]:
        order = self._orders.get(order_id)
        if order is None:
            raise RuntimeError(f"Unknown shadow order: {order_id}")
        order["status"] = "CANCELLED"
        order["remaining_size"] = float(order.get("remaining_size") or 0.0)
        return {
            "exchange_order_id": order_id,
            "status": "CANCELLED",
            "raw": {"mode": "shadow"},
        }
