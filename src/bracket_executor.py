"""
Bracket Executor — live order placement for the 15-minute bracket strategy.

Full lifecycle, both phases, end-to-end:

  Phase 1  ─ Buy momentum_side (YES if BTC up, NO if BTC down) when the
              direction signal fires.  Entry style: FOLLOW_TAKER (FOK).
              A successful placement response is not enough — we explicitly
              confirm the fill before the position is opened. On failure the
              position is not created; the window continues.

  Phase 2  ─ Arm a remembered safe opposite-side level (y_safe) once the
              opposite ask first reaches the configured profitable zone.
              Then wait for the move to continue below y_safe and only buy
              when price later reclaims y_safe on reversal. Entry style:
              FOLLOW_TAKER. We only mark BRACKET_COMPLETE after the second leg
              is explicitly confirmed filled.

  Close    ─ Binary markets auto-resolve at window close.  Both legs pay
              $1 or $0 per share; net receipt = $1 regardless of direction.
              Profit = 1 - x*(1+fee_x) - y*(1+fee_y) per share.

SAFETY GATES (in order)
-----------------------
  1. execute_enabled must be true in config.yaml (crypto_direction section)
  2. LIVE_TRADING_ENABLED=true must be in .env
  3. max_concurrent_brackets caps total open positions
  4. One bracket per asset per 15-minute window
  5. Unfilled Phase 1 orders are CANCELLED at window close
  6. Pending Phase 2 orders are CANCELLED at window close
  7. 15-second retry cooldown on Phase 2 failures

ENTRY STYLE
-----------
Both phases use FOLLOW_TAKER (Fill-Or-Kill):
  - Phase 1: Speed matters — we're capturing a Binance-to-Polymarket lag that
    closes in seconds.  FOLLOW_TAKER fills instantly or fails cleanly.
  - Phase 2: We still use immediate execution, but only AFTER the opposite side
    has first reached a remembered safe level, extended lower, and then
    reclaimed that safe level on reversal.

All actions written to logs/bracket_trades.jsonl.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

try:
    from loguru import logger  # type: ignore[import]
except ImportError:
    import logging
    logger = logging.getLogger(__name__)  # type: ignore[assignment]

from src.fees import max_profitable_opposite_price, taker_fee
from src.models import BracketSignalEvent


# ---------------------------------------------------------------------------
# Position lifecycle states
# ---------------------------------------------------------------------------

class BracketPhase(str, Enum):
    PHASE1_PENDING     = "PHASE1_PENDING"      # Phase 1 order submitted (PASSIVE_LIMIT waiting)
    PHASE1_FILLED      = "PHASE1_FILLED"       # Phase 1 confirmed filled; monitoring for Phase 2
    PHASE2_PENDING     = "PHASE2_PENDING"      # Phase 2 order submitted but not yet confirmed
    BRACKET_COMPLETE   = "BRACKET_COMPLETE"    # Both legs filled — profit locked, window still open
    BRACKET_SETTLED    = "BRACKET_SETTLED"     # Bracket settled at window close — terminal state
    PHASE1_ONLY_CLOSED = "PHASE1_ONLY_CLOSED"  # Window closed with Phase 1 filled, no Phase 2
    HARD_EXITED        = "HARD_EXITED"         # Sold Phase-1 mid-window: 50c stop or final-30s cut
    CANCELLED          = "CANCELLED"           # Order failed, timed out, or window-close cancelled


@dataclass
class BracketPosition:
    """
    Complete mutable state for one bracket position, from signal-fire
    through settlement.  One instance per 15-minute window per asset.
    """
    position_id:     str
    event_id:        str          # links to the originating BracketSignalEvent
    asset:           str          # "BTC" or "ETH"
    window_ts:       int          # 15-minute window start (Unix epoch seconds)
    window_close_ts: int          # window_ts + 900
    momentum_side:   str          # "YES" (BTC/ETH up) or "NO" (BTC/ETH down)
    entry_model:     str          # "lag" or "continuation"
    signal_price:    float        # original signal price before execution chase

    # ── Phase 1 ──────────────────────────────────────────────────────────
    p1_token_id:     str
    p1_initial_shares: float      # original number of shares requested
    p1_price:        float        # price at which the order was placed
    p1_shares:       float        # remaining open shares
    p1_notional_usd: float        # p1_price * p1_shares
    p1_order_id:     str = ""
    p1_fill_price:   float = 0.0  # actual fill price (= p1_price for FOLLOW_TAKER)

    # ── Phase 2 ──────────────────────────────────────────────────────────
    p2_token_id:     str = ""
    p2_price:        float = 0.0
    p2_shares:       float = 0.0
    p2_notional_usd: float = 0.0
    p2_order_id:     str = ""
    p2_fill_price:   float = 0.0  # = p2_price for FOLLOW_TAKER
    # Actual shares filled by Phase 2 (may be < p2_shares for near-full fills).
    # Used at settlement instead of p2_shares so fractional remainders are ignored.
    p2_actual_filled_shares: float = 0.0

    # ── Runtime monitoring ───────────────────────────────────────────────
    phase:                BracketPhase = BracketPhase.PHASE1_PENDING
    min_opposite_price:   float = 999.0  # running floor of opposite-side ask
    safe_opposite_price:  float = 0.0    # first observed safe y price
    dipped_below_safe_price: bool = False  # y later extended below safe_opposite_price
    opened_at:            float = field(default_factory=time.time)
    p1_filled_at:         float = 0.0
    closed_at:            float = 0.0
    fill_check_attempts:  int = 0        # poll counter for PASSIVE_LIMIT P1
    p2_last_attempt_ts:   float = 0.0   # last Phase 2 placement attempt time
    p2_breach_ts:         float = 0.0   # when PHASE2_SAFE_BREACHED was first recorded (latency tracking)
    # Phase 2 resting limit — order ID is non-empty while a GTC resting buy is
    # live on the book.  Cleared on fill, cancel, or hard exit.
    p2_resting_order_id: str = ""
    # Partial Phase 2 resting fill: non-zero when a GTC order partially fills
    # and is then cancelled/expired by the exchange.  The filled shares form a
    # mini-bracket (delta-neutral); remaining p1_shares minus this are unhedged
    # directional exposure.  Used to size hard exits and split settlement PnL.
    p2_partial_filled_shares: float = 0.0
    p2_partial_fill_price:    float = 0.0
    hard_exit_attempted:  bool = False   # prevents repeated hard-exit attempts
    hard_exit_last_attempt_ts: float = 0.0
    hard_exit_reason:     str = ""       # set only by _check_hard_exit (terminal exits)
    hard_exit_fill_price: float = 0.0
    hard_exit_filled_shares: float = 0.0
    hard_exit_order_ids:  list[str] = field(default_factory=list)
    # Set on a partial early exit (Layer 1/3) to block re-firing without polluting
    # hard_exit_reason, which is reserved for semantically terminal exits.
    early_exit_partial_reason: str = ""
    peak_momentum_price: float = 0.0    # running max of momentum-side ask since Phase 1 fill
    phase2_tightened:    bool  = False   # True once Phase 2 safe_y has been tightened to target_y

    # ── Tuning diagnostics ───────────────────────────────────────────────
    signal_minutes_remaining: float = 0.0   # minutes left in window when signal fired (entry filter calibration)
    p2_resting_posted:        bool  = False  # True if a GTC resting P2 order was ever successfully posted
    p2_immediate_placement:   bool  = False  # True when resting order was placed immediately on P1 fill
                                             # (vs normal breach-triggered placement).  Controls whether
                                             # crossback stop also fires in PHASE2_PENDING state.

    # ── Outcome (filled at window close) ─────────────────────────────────
    outcome:        str   = ""    # "YES_WINS" | "NO_WINS" | "UNKNOWN"
    actual_pnl_usd: float = 0.0


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------

class BracketExecutor:
    """
    Converts BracketSignalEvents into real Polymarket orders and manages
    the complete bracket position lifecycle.

    Called from run_bracket_signal_observer() via three hooks:

        await executor.on_signal(event)              # signal fires → Phase 1
        await executor.tick(asset, yes_ask, no_ask)  # every 1s → P1 fill + P2 trigger
        await executor.on_window_close(ts, asset, yes_won)  # window rolls → settle
    """

    _P2_RETRY_COOLDOWN = 15.0   # seconds between Phase 2 retry attempts per position
    _SELL_POSITION_VISIBILITY_WAIT_SECONDS = 0.75
    _SELL_POSITION_VISIBILITY_POLL_SECONDS = 0.10

    def __init__(self, cfg: Any, client: Any) -> None:
        self._cfg = cfg
        self._client = client
        self.execution_mode = str(getattr(client, "execution_mode", "live")).lower()
        self._positions: dict[str, BracketPosition] = {}  # position_id → pos
        self._window_entry_count: dict[str, int] = {}     # "BTC_{ts}" → # Phase-1 entries placed this window
        self._closed_window_summaries: dict[tuple[int, str], dict[str, Any]] = {}
        # Lifetime signal filter counters — written to audit at each window close
        # so we can track which entry-filter rules are blocking the most signals.
        # Keys: filter reason strings (e.g. "LAG_MODEL", "LOW_TIME:4.4min<5.0",
        # "GAP_TO_CEILING:0.032>0.030", "CONCURRENT_SKIP") + "EXECUTED".
        self._filter_stats: dict[str, int] = {}

        audit_path = Path(cfg.bracket_audit_log_path)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        self._audit_path = audit_path

        logger.info(
            "BracketExecutor ready  mode={}  "
            "execute={} phase2={} max_concurrent={}  "
            "p1_style={} p2_style={}  shares={}/leg",
            self.execution_mode,
            cfg.execute_enabled,
            cfg.phase2_enabled,
            cfg.max_concurrent_brackets,
            cfg.phase1_entry_style,
            cfg.phase2_entry_style,
            cfg.phase1_shares,
        )

    @staticmethod
    def _filled_enough(filled_size: float, expected_size: float) -> bool:
        return filled_size >= max(expected_size - 1e-6, expected_size * 0.999)

    @staticmethod
    def _normalized_status(payload: dict[str, Any]) -> str:
        return str(payload.get("status") or payload.get("state") or "").upper()

    @staticmethod
    def _reported_filled_size(payload: dict[str, Any], fallback_size: float = 0.0) -> float:
        try:
            filled_size = float(payload.get("filled_size") or 0.0)
        except (TypeError, ValueError):
            filled_size = 0.0
        if filled_size > 1e-6:
            # Cap by fallback_size (executable_shares) so a second partial-fill
            # attempt can never report more shares than we submitted.
            if fallback_size > 1e-6:
                filled_size = min(filled_size, fallback_size)
            return filled_size
        return max(float(fallback_size or 0.0), 0.0)

    @staticmethod
    def _phase1_stepdown_size(current_shares: float, min_shares: float) -> float:
        current = max(float(current_shares or 0.0), 0.0)
        minimum = max(float(min_shares or 0.0), 0.0)
        # The live crypto lanes intentionally use a 5–10 share window. Only
        # step down inside that regime; falling from 5 to 1 shares in tests or
        # other tiny-share configs would change behavior more than intended.
        if minimum < 5.0 - 1e-9:
            return 0.0
        if current <= minimum + 1e-9:
            return 0.0
        return round(minimum, 6)

    async def _confirm_follow_taker_fill(
        self,
        *,
        order_result: dict[str, Any],
        order_id: str,
        expected_size: float,
        fallback_price: float,
        allow_partial: bool = False,
    ) -> tuple[bool, float, dict[str, Any]]:
        """
        Confirm that a FOLLOW_TAKER / FOK submission actually filled.

        Submission success alone is not enough. We first inspect the immediate
        placement payload, then poll order status briefly if needed.
        """
        last_payload = dict(order_result)
        attempts = max(int(self._cfg.fill_confirmation_attempts), 1)
        delay_seconds = max(float(self._cfg.fill_confirmation_delay_seconds), 0.0)

        for attempt in range(attempts):
            status = self._normalized_status(last_payload)
            filled_size = float(last_payload.get("filled_size") or 0.0)
            avg_fill_raw = float(last_payload.get("average_fill_price") or 0.0)
            avg_fill = avg_fill_raw or fallback_price
            remaining = float(last_payload.get("remaining_size") or 0.0)

            is_filled = (
                self._filled_enough(filled_size, expected_size)
                or (allow_partial and filled_size > 1e-6)
                or (status in {"FILLED", "MATCHED"} and remaining <= 1e-6)
            )
            if is_filled:
                # If average_fill_price is missing from this response, try one
                # follow-up poll to get the actual execution price before falling
                # back to the submitted limit price.  Polymarket's FOK submission
                # response sometimes returns filled_size but omits
                # average_fill_price; the follow-up get_order_status always
                # includes it.  Without this, we record the limit price as the
                # fill price and understate PnL for taker fills where the market
                # gave a better price than the limit.
                if avg_fill_raw <= 0 and order_id and hasattr(self._client, "get_order_status"):
                    try:
                        polled = await self._client.get_order_status(order_id)
                        polled_avg = float(polled.get("average_fill_price") or 0.0)
                        if polled_avg > 0:
                            avg_fill = polled_avg
                            last_payload = polled
                    except Exception:
                        pass  # use fallback_price, not catastrophic
                return True, avg_fill, last_payload
            if status in {"CANCELLED", "EXPIRED", "FAILED", "REJECTED"}:
                return False, 0.0, last_payload

            if attempt + 1 >= attempts or not order_id or not hasattr(self._client, "get_order_status"):
                break
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)
            try:
                last_payload = await self._client.get_order_status(order_id)
            except Exception as exc:
                last_payload = {
                    "status": "UNKNOWN",
                    "error": str(exc),
                    "exchange_order_id": order_id,
                }
                break

        return False, 0.0, last_payload

    async def _sweep_book_sell(
        self,
        *,
        token_id: str,
        shares: float,
        position_id: str,
        asset: str,
        client_order_id_prefix: str,
        dust_shares: float = 0.5,
        fallback_floor: float = 0.01,
    ) -> tuple[float, float, float]:
        """
        Sweep the live bid stack and sell `shares` using FAK orders at each
        bid level, stepping down until all shares are filled or the book is
        exhausted.

        Returns (total_filled, weighted_avg_price, remaining_shares).

        Strategy:
          1. Fetch the order book once — one API call, not N.
          2. Build attempt prices from actual bid levels (highest→lowest),
             so we only try prices where real buyers exist.
          3. At each level place a FAK for the remaining quantity.  Partial
             fills are accepted and accumulated; we keep stepping until
             remaining ≤ dust_shares.
          4. If the order book fetch fails, fall back to a fixed 2¢ ladder
             starting at (best_bid - 2¢) down to fallback_floor.

        This is strictly better than a fixed-price FOK ladder because:
          - We never waste a round-trip at a price with no bids.
          - Partial liquidity at each level is captured instead of skipped.
          - At 100 shares this prevents a single FOK from skipping all
            mid-book liquidity and filling at the bottom of the book.
        """
        # ── 1. Fetch order book and build bid-level attempt prices ────────
        attempt_prices: list[float] = []
        try:
            orderbook = await self._get_orderbook_for_retry(token_id)
            if orderbook is not None:
                bids = sorted(
                    getattr(orderbook, "bids", []) or [],
                    key=lambda lv: float(lv.price),
                    reverse=True,
                )
                seen_prices: set[float] = set()
                for lv in bids:
                    p = round(float(lv.price), 2)
                    if p > 0.01 and p not in seen_prices:
                        attempt_prices.append(p)
                        seen_prices.add(p)
        except Exception as exc:
            logger.warning(
                "BracketExecutor: book sweep — order book fetch failed, "
                "using fixed ladder  asset={}  error={}  position_id={}",
                asset, exc, position_id,
            )

        if not attempt_prices:
            # Fallback: fixed 2¢ ladder 15¢ wide (original behaviour)
            p = round(fallback_floor + 0.15, 2)
            floor = round(max(0.01, fallback_floor), 2)
            while p >= floor - 1e-9:
                attempt_prices.append(round(p, 2))
                p = round(p - 0.02, 2)

        logger.info(
            "BracketExecutor: book sweep sell  asset={}  shares={:.3f}  "
            "bid_levels={}  top_bid={:.4f}  position_id={}",
            asset, shares, len(attempt_prices),
            attempt_prices[0] if attempt_prices else 0.0,
            position_id,
        )

        # ── 2. Sweep: FAK at each bid level, accumulate fills ─────────────
        # After a "no orders found" failure the snapshot price is stale —
        # re-fetch the book so the next attempt targets a real bid instead of
        # iterating through more phantom levels from the original snapshot.
        remaining   = shares
        total_filled = 0.0
        weighted_sum = 0.0   # sum(price * qty) for weighted average
        attempt_idx  = 0

        while attempt_idx < len(attempt_prices) and remaining > dust_shares:
            attempt_price = attempt_prices[attempt_idx]
            attempt_idx  += 1
            try:
                result = await self._client.place_sell_order(
                    token_id=token_id,
                    price=attempt_price,
                    size=remaining,
                    entry_style="FOLLOW_TAKER_PARTIAL",
                    client_order_id=f"{client_order_id_prefix}-{round(attempt_price*100):04d}",
                )
                if not result:
                    continue
                order_id = str(result.get("exchange_order_id") or "")
                filled_ok, confirmed_price, fill_payload = await self._confirm_follow_taker_fill(
                    order_result=result,
                    order_id=order_id,
                    expected_size=remaining,
                    fallback_price=attempt_price,
                    allow_partial=True,
                )
                if not filled_ok:
                    continue
                filled_here = self._reported_filled_size(fill_payload, remaining)
                if filled_here <= 0:
                    continue
                price_here = confirmed_price or attempt_price
                total_filled  += filled_here
                weighted_sum  += price_here * filled_here
                remaining      = round(max(0.0, remaining - filled_here), 6)
                logger.info(
                    "BracketExecutor: book sweep — filled {:.3f} @ {:.4f}  "
                    "remaining={:.3f}  asset={}  position_id={}",
                    filled_here, price_here, remaining, asset, position_id,
                )
            except Exception as exc:
                logger.warning(
                    "BracketExecutor: book sweep attempt failed  "
                    "asset={}  price={:.4f}  error={}  position_id={}",
                    asset, attempt_price, exc, position_id,
                )
                # On "no orders found" the snapshot price is already consumed —
                # re-fetch the book and rebuild remaining attempt prices from
                # the current top bid downward so we skip phantom levels.
                if self._is_fak_no_match_failure(str(exc)):
                    try:
                        fresh_ob = await self._get_orderbook_for_retry(token_id)
                        if fresh_ob and getattr(fresh_ob, "bids", None):
                            fresh_bids = sorted(
                                fresh_ob.bids,
                                key=lambda lv: float(lv.price),
                                reverse=True,
                            )
                            seen: set[float] = set()
                            fresh_prices: list[float] = []
                            for lv in fresh_bids:
                                p = round(float(lv.price), 2)
                                if p > fallback_floor and p < attempt_price and p not in seen:
                                    fresh_prices.append(p)
                                    seen.add(p)
                            if fresh_prices:
                                # Replace remaining stale levels with live ones
                                attempt_prices = fresh_prices
                                attempt_idx    = 0
                                logger.info(
                                    "BracketExecutor: book sweep refreshed after stale bid  "
                                    "asset={}  stale_price={:.4f}  new_top={:.4f}  "
                                    "levels={}  position_id={}",
                                    asset, attempt_price, fresh_prices[0],
                                    len(fresh_prices), position_id,
                                )
                    except Exception as refresh_exc:
                        logger.warning(
                            "BracketExecutor: book sweep refresh failed  "
                            "asset={}  error={}  position_id={}",
                            asset, refresh_exc, position_id,
                        )

        avg_price = round(weighted_sum / total_filled, 6) if total_filled > 0 else 0.0
        return total_filled, avg_price, remaining

    async def _get_orderbook_for_retry(self, token_id: str):
        getter = getattr(self._client, "get_orderbook", None)
        if callable(getter):
            return await getter(token_id)
        inner_client = getattr(self._client, "_client", None)
        inner_getter = getattr(inner_client, "get_orderbook", None)
        if callable(inner_getter):
            return await inner_getter(token_id)
        return None

    async def _marketable_book_context(
        self,
        *,
        token_id: str,
        limit_price: float,
        shares: float,
        side: str,
    ) -> dict[str, Any]:
        try:
            orderbook = await self._get_orderbook_for_retry(token_id)
        except Exception as exc:
            return {"orderbook_error": str(exc)}
        if orderbook is None:
            return {}

        if side == "SELL":
            levels = list(getattr(orderbook, "bids", []) or [])
        else:
            levels = list(getattr(orderbook, "asks", []) or [])
        best_price = float(levels[0].price) if levels else 0.0
        marketable_depth = 0.0
        for level in levels:
            level_price = float(level.price)
            marketable = level_price >= limit_price if side == "SELL" else level_price <= limit_price
            if not marketable:
                break
            marketable_depth += float(level.size)
        executable_shares = min(float(shares), marketable_depth)

        return {
            "best_price": round(best_price, 6),
            "marketable_depth": round(marketable_depth, 6),
            "executable_shares": round(executable_shares, 6),
            "marketable_now": bool(best_price > 0 and executable_shares + 1e-9 >= shares),
        }

    async def _phase1_retry_context(
        self,
        *,
        token_id: str,
        limit_price: float,
        shares: float,
    ) -> dict[str, Any]:
        context = await self._marketable_book_context(
            token_id=token_id,
            limit_price=limit_price,
            shares=shares,
            side="BUY",
        )
        if not context:
            return context
        return {
            "best_ask": context.get("best_price", 0.0),
            "marketable_depth": context.get("marketable_depth", 0.0),
            "marketable_now": bool(context.get("marketable_now", False)),
            "executable_shares": context.get("executable_shares", 0.0),
        }

    def _phase1_retry_ceiling(self, event: BracketSignalEvent, initial_limit: float) -> float:
        retry_to_cap = bool(getattr(self._cfg, "phase1_follow_taker_retry_to_strategy_cap", False))

        # Resolve the strategy-level cap once; both retry_to_cap and the
        # lag-conditioned path use it, and both must respect the same
        # continuation / band-touch sub-caps.
        strategy_cap = float(getattr(self._cfg, "entry_range_high", initial_limit) or initial_limit)
        entry_model = str(event.entry_model or "").lower()
        if entry_model == "continuation":
            continuation_cap = float(
                getattr(self._cfg, "continuation_max_momentum_price", strategy_cap) or strategy_cap
            )
            strategy_cap = min(strategy_cap, continuation_cap)
        elif entry_model == "band_touch":
            band_cap = float(
                getattr(self._cfg, "immediate_band_entry_high", strategy_cap) or strategy_cap
            )
            strategy_cap = min(strategy_cap, band_cap)

        if retry_to_cap:
            return round(max(initial_limit, min(0.99, strategy_cap)), 4)

        # Lag-conditioned retry ceiling: if the signal had a strong GBM lag gap,
        # the retry is allowed to chase up to signal_price + lag_gap * multiplier.
        # Budget reasoning: if lag_gap = 0.04 and multiplier = 0.5, we pay at most
        # 2c above signal price — still 2c below GBM fair value, edge is positive.
        # Hard cap at entry_range_high so the strategy ceiling is never crossed.
        # Disabled (multiplier = 0.0) by default; opt-in via phase1_lag_retry_multiplier.
        lag_retry_multiplier = float(
            getattr(self._cfg, "phase1_lag_retry_multiplier", 0.0) or 0.0
        )
        if lag_retry_multiplier > 0:
            lag_gap = float(getattr(event, "lag_gap", 0.0) or 0.0)
            if lag_gap > 0:
                signal_price = float(
                    getattr(event, "momentum_price", initial_limit) or initial_limit
                )
                lag_ceiling = round(signal_price + lag_gap * lag_retry_multiplier, 4)
                lag_ceiling = min(lag_ceiling, strategy_cap, 0.99)
                lag_ceiling = max(lag_ceiling, initial_limit)
                return round(lag_ceiling, 4)

        return round(initial_limit, 4)

    @staticmethod
    def _exception_diagnostics(exc: BaseException) -> dict[str, str]:
        cause = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
        details = {
            "exception_type": exc.__class__.__name__,
            "exception_source": f"{exc.__class__.__module__}.{exc.__class__.__name__}",
            "exception_message": str(exc),
            "cause_type": "",
            "cause_source": "",
            "cause_message": "",
        }
        if cause is not None:
            details["cause_type"] = cause.__class__.__name__
            details["cause_source"] = f"{cause.__class__.__module__}.{cause.__class__.__name__}"
            details["cause_message"] = str(cause)
        return details

    @staticmethod
    def _is_request_exception_failure(*, error: str = "", details: dict[str, str] | None = None) -> bool:
        text = (error or "").lower()
        if "request exception" in text or "status_code=none" in text:
            return True
        if not details:
            return False
        cause_message = str(details.get("cause_message") or "").lower()
        return "request exception" in cause_message or "status_code=none" in cause_message

    async def _refresh_client_for_retry(self) -> dict[str, Any]:
        refresher = getattr(self._client, "refresh_live_order_session", None)
        if not callable(refresher):
            return {"attempted": False, "ok": False, "reason": "refresh_unavailable"}
        try:
            payload = await refresher()
            if isinstance(payload, dict):
                return {
                    "attempted": True,
                    "ok": bool(payload.get("refreshed", True)),
                    **payload,
                }
            return {"attempted": True, "ok": True}
        except Exception as exc:
            details = self._exception_diagnostics(exc)
            return {
                "attempted": True,
                "ok": False,
                **details,
            }

    @staticmethod
    def _should_retry_follow_taker_failure(*, status: str = "", error: str = "") -> bool:
        text = (error or "").lower()
        normalized = (status or "").upper()
        if "fully filled or killed" in text or "couldn't be fully filled" in text:
            return True
        if normalized in {"CANCELLED", "EXPIRED"}:
            return True
        return False

    @staticmethod
    def _is_allowance_failure(error: str) -> bool:
        text = (error or "").lower()
        return "not enough balance / allowance" in text or "not enough balance" in text

    @staticmethod
    def _is_fak_no_match_failure(error: str) -> bool:
        text = (error or "").lower()
        return (
            "no orders found to match with fak order" in text
            or "fak orders are partially filled or killed if no match is found" in text
        )

    @staticmethod
    def _round_shares(size: float) -> float:
        return round(max(size, 0.0), 3)

    @staticmethod
    def _extract_position_quantity(payload: dict[str, Any]) -> float:
        candidates = [
            payload.get("quantity"),
            payload.get("size"),
            payload.get("shares"),
            payload.get("balance"),
            payload.get("remaining_size"),
            payload.get("filled_size"),
        ]
        raw = payload.get("raw")
        if isinstance(raw, dict):
            candidates.extend(
                [
                    raw.get("quantity"),
                    raw.get("size"),
                    raw.get("shares"),
                    raw.get("balance"),
                ]
            )
        for candidate in candidates:
            try:
                value = float(candidate or 0.0)
            except (TypeError, ValueError):
                continue
            if value > 0:
                return round(value, 6)
        return 0.0

    @staticmethod
    def _extract_position_average_price(payload: dict[str, Any], fallback_price: float) -> float:
        candidates = [
            payload.get("avg_price"),
            payload.get("avgPrice"),
            payload.get("average_price"),
            payload.get("averagePrice"),
            payload.get("average_fill_price"),
            payload.get("entry_price"),
            payload.get("entryPrice"),
            payload.get("price"),
        ]
        raw = payload.get("raw")
        if isinstance(raw, dict):
            candidates.extend(
                [
                    raw.get("avg_price"),
                    raw.get("avgPrice"),
                    raw.get("average_price"),
                    raw.get("averagePrice"),
                    raw.get("entry_price"),
                    raw.get("entryPrice"),
                    raw.get("price"),
                ]
            )
        for candidate in candidates:
            try:
                value = float(candidate or 0.0)
            except (TypeError, ValueError):
                continue
            if value > 0:
                return round(value, 6)
        return round(max(fallback_price, 0.0), 6)

    async def _available_token_position_shares(self, token_id: str) -> float | None:
        """
        Return the currently visible wallet balance for a conditional token.

        This is used by the live hard-exit path so we do not keep trying to
        sell more shares than Polymarket currently recognizes as spendable.
        Returns:
          - float >= 0 when position visibility is available
          - None when position visibility could not be queried at all
        """
        get_positions = getattr(self._client, "get_positions", None)
        if not callable(get_positions) or not token_id:
            return None

        try:
            positions = await get_positions()
        except Exception:
            return None

        best_qty = 0.0
        saw_match = False
        for item in positions or []:
            item_token_id = str(
                item.get("token_id")
                or item.get("asset")
                or item.get("asset_id")
                or item.get("tokenId")
                or ""
            )
            if item_token_id != token_id:
                continue
            saw_match = True
            qty = self._extract_position_quantity(item)
            if qty > best_qty:
                best_qty = qty
        if not saw_match:
            return None
        return round(best_qty, 6)

    async def _wait_for_visible_token_position(
        self,
        token_id: str,
        *,
        min_shares: float = 0.001,
        timeout_seconds: float | None = None,
    ) -> float | None:
        """
        Wait briefly for a freshly bought conditional token to become spendable.

        Phase 1 can fill before the token balance is immediately visible to
        Polymarket's sell path. Hard exits should therefore poll for spendable
        token visibility after an allowance refresh instead of immediately
        assuming the position cannot be sold.
        """
        if not token_id:
            return None

        timeout = (
            self._SELL_POSITION_VISIBILITY_WAIT_SECONDS
            if timeout_seconds is None
            else max(float(timeout_seconds), 0.0)
        )
        poll_seconds = max(float(self._SELL_POSITION_VISIBILITY_POLL_SECONDS), 0.0)
        deadline = time.monotonic() + timeout
        last_visible: float | None = None

        while True:
            visible = await self._available_token_position_shares(token_id)
            if visible is not None:
                last_visible = visible
                if visible + 1e-6 >= max(min_shares, 0.0):
                    return visible
            if time.monotonic() >= deadline or poll_seconds <= 0:
                break
            await asyncio.sleep(poll_seconds)

        return last_visible

    async def _prime_token_sell_readiness(self, token_id: str) -> None:
        """
        Best-effort sell-side allowance refresh right after Phase 1 fills.

        This keeps the signal path intact while improving the odds that a fast
        5-minute hard exit can sell the newly bought token immediately.

        Calls ensure_allowance first (approves the USDC spend), then waits for
        the token balance to propagate into the portfolio API.  Without the
        wait, the stop could fire in the next tick and see visible_position=0
        (token still settling), causing every sell attempt to break immediately
        before placing any order.
        """
        ensure_allowance = getattr(self._client, "ensure_token_sell_allowance", None)
        if not token_id:
            return
        if callable(ensure_allowance):
            try:
                await ensure_allowance(token_id)
            except Exception as exc:
                logger.warning(
                    "BracketExecutor: post-fill sell readiness refresh failed  token={} error={}",
                    token_id,
                    exc,
                )
        # Wait for the token to appear as spendable in the portfolio.  The CLOB
        # fill completes before the balance is visible; without this wait a hard
        # exit firing seconds later will see 0 shares and never place any order.
        visible = await self._wait_for_visible_token_position(token_id)
        if visible is None or visible <= 1e-6:
            logger.warning(
                "BracketExecutor: token not yet visible after fill readiness wait  token={}",
                token_id,
            )

    async def _reconcile_ambiguous_phase1_submission(
        self,
        *,
        token_id: str,
        market_id: str,
        client_order_id: str,
        min_shares: float,
        fallback_price: float,
    ) -> dict[str, Any] | None:
        get_open_orders = getattr(self._client, "get_open_orders", None)
        if callable(get_open_orders):
            try:
                open_orders = await get_open_orders()
            except Exception:
                open_orders = []
            for item in open_orders or []:
                if str(item.get("client_order_id") or "") != client_order_id:
                    continue
                exchange_order_id = str(item.get("exchange_order_id") or "")
                if exchange_order_id and hasattr(self._client, "get_order_status"):
                    try:
                        status = await self._client.get_order_status(exchange_order_id)
                    except Exception:
                        status = {}
                    filled_size = float(status.get("filled_size") or 0.0)
                    if filled_size + 1e-9 >= min_shares:
                        return {
                            "exchange_order_id": exchange_order_id,
                            "status": str(status.get("status") or "MATCHED"),
                            "filled_size": filled_size,
                            "average_fill_price": float(
                                status.get("average_fill_price") or fallback_price
                            ),
                            "remaining_size": float(status.get("remaining_size") or 0.0),
                            "raw": status.get("raw") or status,
                            "reconciled_source": "open_order_status",
                        }

                filled_size = float(item.get("filled_size") or 0.0)
                if filled_size + 1e-9 >= min_shares:
                    return {
                        "exchange_order_id": exchange_order_id,
                        "status": str(item.get("status") or "MATCHED"),
                        "filled_size": filled_size,
                        "average_fill_price": float(item.get("price") or fallback_price),
                        "remaining_size": float(item.get("remaining_size") or 0.0),
                        "raw": item,
                        "reconciled_source": "open_order",
                    }

        get_positions = getattr(self._client, "get_positions", None)
        if callable(get_positions):
            try:
                positions = await get_positions()
            except Exception:
                positions = []
            best_match: dict[str, Any] | None = None
            best_qty = 0.0
            for item in positions or []:
                item_market_id = str(
                    item.get("market_id")
                    or item.get("conditionId")
                    or item.get("market")
                    or ""
                )
                item_token_id = str(
                    item.get("token_id")
                    or item.get("asset")
                    or item.get("asset_id")
                    or item.get("tokenId")
                    or ""
                )
                if market_id and item_market_id and item_market_id != market_id:
                    continue
                if item_token_id != token_id:
                    continue
                qty = self._extract_position_quantity(item)
                if qty > best_qty:
                    best_match = item
                    best_qty = qty
            if best_match is not None and best_qty + 1e-9 >= min_shares:
                return {
                    "exchange_order_id": "",
                    "status": "MATCHED",
                    "filled_size": best_qty,
                    "average_fill_price": self._extract_position_average_price(
                        best_match,
                        fallback_price,
                    ),
                    "remaining_size": 0.0,
                    "raw": best_match,
                    "reconciled_source": "positions",
                }

        return None

    def _build_hard_exit_attempt_prices(
        self,
        primary_sell_price: float,
        *,
        include_emergency: bool = False,
        mark: float | None = None,
    ) -> list[float]:
        primary_sell_price = round(max(0.01, primary_sell_price), 4)
        market_through_cents = max(
            float(getattr(self._cfg, "hard_exit_market_through_cents", 0.02) or 0.0),
            0.0,
        )
        fallback_step_cents = max(
            float(getattr(self._cfg, "hard_exit_fallback_step_cents", 0.0) or 0.0),
            0.0,
        )
        normal_floor = round(
            max(
                0.01,
                float(getattr(self._cfg, "hard_exit_min_sell_price", 0.01) or 0.01),
            ),
            4,
        )
        # On emergency retries, use the emergency floor — which must be ≤ normal
        # floor so the ladder extends further down into crashing markets.
        # This is the ONLY path that wires hard_exit_emergency_min_sell_price into
        # the sell-price ladder; without it the config key has no effect.
        emergency_floor = round(
            max(
                0.01,
                float(getattr(self._cfg, "hard_exit_emergency_min_sell_price", normal_floor) or normal_floor),
            ),
            4,
        )
        min_sell_price = min(normal_floor, emergency_floor) if include_emergency else normal_floor
        attempt_prices = [primary_sell_price]
        fallback_prices: list[float] = []
        if market_through_cents > 0:
            fallback_prices.append(
                round(max(min_sell_price, primary_sell_price - market_through_cents), 4)
            )
        has_fallback_ladder = market_through_cents > 0 or fallback_step_cents > 0
        ladder_floor = min_sell_price
        if fallback_step_cents > 0 and ladder_floor < primary_sell_price:
            next_price = primary_sell_price - fallback_step_cents
            while next_price >= ladder_floor - 1e-9:
                fallback_prices.append(round(max(ladder_floor, next_price), 4))
                next_price -= fallback_step_cents
        for candidate in fallback_prices:
            if candidate < primary_sell_price and candidate not in attempt_prices:
                attempt_prices.append(candidate)
        # Mark-anchored floor extension: when the market has crashed below the
        # ladder floor, append a last-resort price just below the current mark so
        # we always have at least one attempt in the same price neighbourhood as
        # actual buyers.  Without this, the bot retries [0.54→0.40] every tick
        # while real buyers sit at 0.24 and we never fill.
        # NOTE: this is intentionally independent of market_through_cents — the
        # old gate (market_through_cents > 0) was the bug that disabled it.
        if mark is not None and mark > 0 and has_fallback_ladder:
            # Offset 0.08 instead of 0.02: thin Polymarket books have wide spreads;
            # the bid is often 5–15c below the mark and 0.02 never reaches it.
            mark_floor = round(max(0.01, mark - 0.08), 4)
            if mark_floor < (min(attempt_prices) - 1e-6):
                attempt_prices.append(mark_floor)
        return attempt_prices

    # ================================================================== #
    # ENTRY FILTER — skip Phase 1 when Phase 2 arm is historically unlikely
    # ================================================================== #

    def _check_entry_filter(self, event: BracketSignalEvent) -> tuple[bool, str]:
        """
        Return (skip, reason).  skip=True means: do not place Phase 1.

        Three independent checks (any failure skips):
          1. entry_model == "lag":  arm rate is 17% vs 45% for continuation.
             Lag entries capture sharp Binance-to-Poly gaps; those moves rarely
             reverse enough to let opposite-side prices reach the profitable ceiling.
          2. gap_to_ceiling > threshold:  opposite_price - profitable_ceiling is
             too large; the market would need an unusually big move to arm Phase 2.
          3. minutes_remaining < threshold:  too little window time for Phase 2
             to arm, breach, and fill before the market resolves.

        Disabled by default (entry_filter_enabled=False).
        """
        if not bool(getattr(self._cfg, "entry_filter_enabled", False)):
            return False, ""

        # 1. Entry model filter
        if bool(getattr(self._cfg, "entry_filter_skip_lag_model", True)):
            if event.entry_model == "lag":
                return True, "LAG_MODEL"

        # 2. Gap-to-ceiling filter
        max_gap = float(getattr(self._cfg, "entry_filter_max_gap_to_ceiling", 0.025))
        if max_gap > 0:
            profitable_ceiling = max_profitable_opposite_price(
                event.momentum_price, min_net_margin=0.0, category="crypto price"
            )
            gap = event.opposite_price - profitable_ceiling
            if gap > max_gap:
                return True, f"GAP_TO_CEILING:{gap:.4f}>{max_gap}"

        # 3. Time filter
        min_mins = float(getattr(self._cfg, "entry_filter_min_minutes_remaining", 7.0))
        if min_mins > 0 and event.minutes_remaining < min_mins:
            return True, f"LOW_TIME:{event.minutes_remaining:.1f}min<{min_mins}"

        return False, ""

    # ================================================================== #
    # PHASE 1 — entry on signal fire
    # ================================================================== #

    async def on_signal(self, event: BracketSignalEvent) -> bool:
        """
        Place the Phase 1 buy order (momentum_side) when a signal fires.

        FOLLOW_TAKER (default): FOK order fills immediately on a successful
        response from the CLOB.  No exception = filled.  We mark PHASE1_FILLED
        right away without polling.

        PASSIVE_LIMIT (fallback): order rests on the book.  tick() polls for
        fill confirmation via get_order_status().

        Returns True if an order was submitted, False if skipped.
        """
        if not self._cfg.execute_enabled:
            logger.debug("BracketExecutor: execute_enabled=false — signal skipped")
            return False

        # ── Guard: max entries per asset per window ───────────────────────
        # Default (max_entries_per_window=1) preserves original one-per-window
        # behaviour.  Set to 2+ to allow re-entry after a BRACKET_COMPLETE:
        # once both legs are locked the position is market-neutral so the slot
        # is genuinely free for another Phase-1 in the same window.
        window_key = f"{event.asset}_{event.window_open_ts}"
        entries_so_far = self._window_entry_count.get(window_key, 0)
        max_entries = int(getattr(self._cfg, "max_entries_per_window", 1) or 1)
        if entries_so_far >= max_entries:
            logger.warning(
                "BracketExecutor: window entry limit reached  asset={} window={} "
                "entries={} max={} — skip",
                event.asset, event.window_open_ts, entries_so_far, max_entries,
            )
            return False

        # ── Guard: max concurrent positions ──────────────────────────────
        # BRACKET_COMPLETE is intentionally excluded: both legs are already locked
        # (profit guaranteed) and the position is just waiting for window settlement.
        # Excluding it frees the slot immediately after Phase 2 fills, so the next
        # window can enter without waiting up to ~15 minutes for the window to close.
        active = sum(
            1 for p in self._positions.values()
            if p.phase in (
                BracketPhase.PHASE1_PENDING,
                BracketPhase.PHASE1_FILLED,
                BracketPhase.PHASE2_PENDING,
            )
        )
        if active >= self._cfg.max_concurrent_brackets:
            logger.warning(
                "BracketExecutor: max_concurrent_brackets={} reached — skip  "
                "(BRACKET_COMPLETE positions do not count toward this limit)",
                self._cfg.max_concurrent_brackets,
            )
            self._filter_stats["CONCURRENT_SKIP"] = self._filter_stats.get("CONCURRENT_SKIP", 0) + 1
            return False

        # ── Entry filter: skip Phase 1 if Phase 2 arm is unlikely ───────
        skip, filter_reason = self._check_entry_filter(event)
        if skip:
            logger.info(
                "BracketExecutor: entry filter — Phase 1 skipped  asset={}  reason={}  "
                "model={}  mp={:.4f}  opp={:.4f}  mins={:.1f}",
                event.asset, filter_reason, event.entry_model,
                event.momentum_price, event.opposite_price, event.minutes_remaining,
            )
            self._audit({
                "type": "SIGNAL_FILTERED",
                "asset": event.asset,
                "event_id": event.event_id,
                "reason": filter_reason,
                "entry_model": event.entry_model,
                "momentum_price": round(event.momentum_price, 4),
                "opposite_price": round(event.opposite_price, 4),
                "minutes_remaining": round(event.minutes_remaining, 2),
                "chop_score": round(float(getattr(event, "chop_score", 0.0) or 0.0), 3),
                "lag_gap": round(float(getattr(event, "lag_gap", 0.0) or 0.0), 4),
            })
            self._filter_stats[filter_reason] = self._filter_stats.get(filter_reason, 0) + 1
            return False

        # ── Token IDs from signal event ───────────────────────────────────
        momentum_token_id = (
            event.yes_token_id if event.momentum_side == "YES" else event.no_token_id
        )
        opposite_token_id = (
            event.no_token_id if event.momentum_side == "YES" else event.yes_token_id
        )

        if not momentum_token_id or momentum_token_id in ("", "MISSING"):
            logger.error(
                "BracketExecutor: momentum token missing  event_id={} — skip",
                event.event_id,
            )
            return False

        # ── Latency tracking: stamp when signal enters the executor ─────
        signal_enter_ts = time.time()

        # ── Confirmation gate: optional delay + price re-validation ──────
        # After the signal fires we sleep signal_confirmation_delay_seconds,
        # then re-fetch the live ask for the momentum token.  If the price has
        # reversed (below entry_range_low) or run too far (above entry_range_high)
        # we skip the trade entirely — this is the primary defence against the
        # "buy then immediate crossback" loss pattern seen in 15m windows.
        _gate_delay = float(getattr(self._cfg, "signal_confirmation_delay_seconds", 0.0) or 0.0)
        _confirmed_signal_price: float = 0.0   # set by gate; 0 = use event price
        if _gate_delay > 0.0:
            logger.info(
                "BracketExecutor: confirmation gate — sleeping {:.0f}s before Phase 1  "
                "asset={} side={} original_price={:.4f} window_close_in={:.0f}s",
                _gate_delay, event.asset, event.momentum_side,
                event.momentum_price, event.window_close_ts - time.time(),
            )
            await asyncio.sleep(_gate_delay)

            # Check minimum window time remaining after the gate
            _secs_post_gate = event.window_close_ts - time.time()
            _gate_min_mins  = float(getattr(self._cfg, "signal_confirmation_min_minutes_remaining", 1.0) or 1.0)
            if _secs_post_gate < _gate_min_mins * 60:
                logger.info(
                    "BracketExecutor: confirmation gate — SKIP (window time expired)  "
                    "asset={} secs_remaining={:.0f} min_required={:.0f}s",
                    event.asset, _secs_post_gate, _gate_min_mins * 60,
                )
                self._filter_stats["GATE_LOW_TIME"] = self._filter_stats.get("GATE_LOW_TIME", 0) + 1
                self._audit({
                    "type": "SIGNAL_FILTERED",
                    "asset": event.asset,
                    "event_id": event.event_id,
                    "reason": "CONFIRMATION_GATE_LOW_TIME",
                    "gate_delay_seconds": _gate_delay,
                    "secs_remaining": round(_secs_post_gate, 1),
                })
                return False

            # Re-fetch live momentum-token ask and validate it is still in range
            _gate_entry_low  = float(getattr(self._cfg, "entry_range_low",  0.50) or 0.50)
            _gate_entry_high = float(getattr(self._cfg, "entry_range_high", 0.99) or 0.99)
            try:
                _gate_ctx  = await self._phase1_retry_context(
                    token_id=momentum_token_id,
                    limit_price=event.momentum_price,
                    shares=max(round(self._cfg.phase1_shares, 3), self._cfg.min_bracket_shares),
                )
                _gate_ask = float(_gate_ctx.get("best_ask") or 0.0)
                if _gate_ask > 0:
                    if _gate_ask < _gate_entry_low or _gate_ask > _gate_entry_high:
                        logger.info(
                            "BracketExecutor: confirmation gate — SKIP (price out of range)  "
                            "asset={} side={} original={:.4f} gate_ask={:.4f} "
                            "range=[{:.4f}, {:.4f}]",
                            event.asset, event.momentum_side,
                            event.momentum_price, _gate_ask,
                            _gate_entry_low, _gate_entry_high,
                        )
                        self._filter_stats["GATE_PRICE_MISS"] = self._filter_stats.get("GATE_PRICE_MISS", 0) + 1
                        self._audit({
                            "type": "SIGNAL_FILTERED",
                            "asset": event.asset,
                            "event_id": event.event_id,
                            "reason": "CONFIRMATION_GATE_PRICE_MISS",
                            "original_price": round(event.momentum_price, 4),
                            "gate_ask":        round(_gate_ask, 4),
                            "entry_range_low":  _gate_entry_low,
                            "entry_range_high": _gate_entry_high,
                            "gate_delay_seconds": _gate_delay,
                        })
                        return False
                    # Gate passed — use the freshly-confirmed ask as signal_price
                    # so entry_price is anchored to current market, not the stale event price.
                    _confirmed_signal_price = _gate_ask
                    logger.info(
                        "BracketExecutor: confirmation gate — PASSED  "
                        "asset={} side={} original_price={:.4f} confirmed_ask={:.4f}",
                        event.asset, event.momentum_side,
                        event.momentum_price, _gate_ask,
                    )
                else:
                    logger.warning(
                        "BracketExecutor: confirmation gate — ask fetch returned 0, "
                        "proceeding with original price  asset={}",
                        event.asset,
                    )
            except Exception as _gate_exc:
                logger.warning(
                    "BracketExecutor: confirmation gate price fetch failed — "
                    "proceeding with original price  asset={} exc={}",
                    event.asset, _gate_exc,
                )

        # ── Size: fixed share count for parity with the observer report ──
        signal_price = round(_confirmed_signal_price or event.momentum_price, 4)
        target_shares = max(
            round(self._cfg.phase1_shares, 3),
            self._cfg.min_bracket_shares,
        )
        min_shares = max(round(self._cfg.min_bracket_shares, 3), 0.001)
        shares = target_shares
        position_id = str(uuid.uuid4())[:12]
        entry_style = self._cfg.phase1_entry_style
        chase_cents = max(float(getattr(self._cfg, "phase1_max_chase_cents", 0.0) or 0.0), 0.0)
        entry_price = signal_price
        strategy_entry_cap = float(getattr(self._cfg, "entry_range_high", 0.99) or 0.99)
        entry_model = str(event.entry_model or "").lower()
        if entry_model == "continuation":
            strategy_entry_cap = min(
                strategy_entry_cap,
                float(getattr(self._cfg, "continuation_max_momentum_price", strategy_entry_cap) or strategy_entry_cap),
            )
        elif entry_model == "band_touch":
            strategy_entry_cap = min(
                strategy_entry_cap,
                float(getattr(self._cfg, "immediate_band_entry_high", strategy_entry_cap) or strategy_entry_cap),
            )
        if entry_style == "FOLLOW_TAKER" and chase_cents > 0:
            # Small controlled chase so we can still lock x when the book lifts
            # by a tick between signal snapshot and order submission, but never
            # above the strategy's own entry band ceiling.
            entry_price = round(
                min(
                    0.99,
                    strategy_entry_cap,
                    signal_price + chase_cents,
                ),
                4,
            )

        logger.info(
            "BracketExecutor: ▶ Phase 1  asset={} side={} style={} "
            "signal_price={:.4f} submit_limit={:.4f} chase={:.4f} "
            "shares={:.1f} notional=${:.2f}",
            event.asset, event.momentum_side, entry_style,
            signal_price, entry_price, entry_price - signal_price,
            shares, entry_price * shares,
        )

        retry_budget = max(int(getattr(self._cfg, "phase1_follow_taker_retry_attempts", 0) or 0), 0)
        retry_delay = max(float(getattr(self._cfg, "phase1_follow_taker_retry_delay_seconds", 0.0) or 0.0), 0.0)
        retry_ceiling_price = self._phase1_retry_ceiling(event, entry_price)
        attempt_log: list[dict[str, Any]] = []
        result: dict[str, Any] | None = None
        fok_submit_ts: float = 0.0  # stamped just before place_buy_order; 0 if never reached
        order_id = ""
        fill_payload: dict[str, Any] = {}
        fill_price = 0.0
        phase1_filled = entry_style != "FOLLOW_TAKER"

        for attempt_index in range(retry_budget + 1):
            attempt_price = entry_price if attempt_index == 0 else retry_ceiling_price

            # On the first FOLLOW_TAKER attempt, optionally skip the pre-submission
            # orderbook fetch (phase1_skip_depth_precheck).  Submitting the FOK
            # immediately saves ~100–300 ms on the hot path; the exchange 400
            # rejection is the safety net if depth isn't there.  On retries we
            # always fetch so the lag-conditioned ceiling gate works correctly.
            skip_depth_precheck = (
                attempt_index == 0
                and entry_style == "FOLLOW_TAKER"
                and bool(getattr(self._cfg, "phase1_skip_depth_precheck", False))
            )
            if skip_depth_precheck:
                retry_context: dict[str, Any] = {}
                shares = target_shares
            else:
                retry_context = await self._phase1_retry_context(
                    token_id=momentum_token_id,
                    limit_price=attempt_price,
                    shares=target_shares,
                )
                # On retries, abort if the ask has already fallen below the original
                # signal price — the trade thesis is gone and retrying would be
                # chasing a falling market (e.g. FOK failed because book was thin
                # during a fast move and price continued lower).
                if attempt_index > 0:
                    retry_ask = float(retry_context.get("best_ask") or 0.0)
                    if retry_ask > 0 and retry_ask < signal_price:
                        logger.info(
                            "BracketExecutor: Phase 1 retry aborted — ask below signal price  "
                            "asset={} position_id={} attempt={} signal_price={:.4f} ask={:.4f}",
                            event.asset, position_id, attempt_index + 1, signal_price, retry_ask,
                        )
                        attempt_log.append({
                            "attempt": attempt_index + 1,
                            "submit_limit_price": attempt_price,
                            "status": "RETRY_ABORTED_FALLING_PRICE",
                            "signal_price": signal_price,
                            "current_ask": retry_ask,
                        })
                        break
                executable_shares = self._round_shares(float(retry_context.get("executable_shares") or 0.0))
                if executable_shares + 1e-9 < min_shares:
                    best_ask = float(retry_context.get("best_ask") or 0.0)
                    can_retry_for_lift = (
                        attempt_index < retry_budget
                        and retry_ceiling_price > attempt_price + 1e-9
                        and best_ask > 0.0
                        and best_ask <= retry_ceiling_price + 1e-9
                    )
                    logger.info(
                        "BracketExecutor: Phase 1 skipped for thin depth  asset={} position_id={} "
                        "attempt={} best_ask={} marketable_depth={:.2f} executable={:.3f} "
                        "min_required={:.3f} limit={:.4f}",
                        event.asset,
                        position_id,
                        attempt_index + 1,
                        retry_context.get("best_ask", 0.0),
                        float(retry_context.get("marketable_depth") or 0.0),
                        executable_shares,
                        min_shares,
                        attempt_price,
                    )
                    attempt_log.append(
                        {
                            "attempt": attempt_index + 1,
                            "submit_limit_price": attempt_price,
                            "status": "RETRY_SKIPPED" if attempt_index > 0 else "DEPTH_TOO_THIN",
                            "min_required_shares": min_shares,
                            **retry_context,
                        }
                    )
                    if can_retry_for_lift:
                        logger.info(
                            "BracketExecutor: Phase 1 retrying after thin depth  asset={} "
                            "position_id={} attempt={} best_ask={:.4f} retry_limit={:.4f}",
                            event.asset,
                            position_id,
                            attempt_index + 1,
                            best_ask,
                            retry_ceiling_price,
                        )
                        if retry_delay > 0:
                            await asyncio.sleep(retry_delay)
                        continue
                    break
                shares = executable_shares

            try:
                fok_submit_ts = time.time()
                result = await self._client.place_buy_order(
                    token_id=momentum_token_id,
                    price=attempt_price,
                    size=shares,
                    entry_style=entry_style,
                    client_order_id=position_id,
                )
            except Exception as exc:
                error_text = str(exc)
                error_details = self._exception_diagnostics(exc)
                request_exception_failure = self._is_request_exception_failure(
                    error=error_text,
                    details=error_details,
                )
                reconciled_result: dict[str, Any] | None = None
                retryable = (
                    entry_style == "FOLLOW_TAKER"
                    and attempt_index < retry_budget
                    and not request_exception_failure
                    and self._should_retry_follow_taker_failure(error=error_text)
                )
                refresh_payload: dict[str, Any] = {}
                if request_exception_failure:
                    refresh_payload = await self._refresh_client_for_retry()
                    reconciled_result = await self._reconcile_ambiguous_phase1_submission(
                        token_id=momentum_token_id,
                        market_id=event.market_id,
                        client_order_id=position_id,
                        min_shares=min_shares,
                        fallback_price=attempt_price,
                    )
                if reconciled_result is not None:
                    result = reconciled_result
                    attempt_log.append(
                        {
                            "attempt": attempt_index + 1,
                            "submit_limit_price": attempt_price,
                            "status": "RECONCILED_MATCHED",
                            "order_id": str(result.get("exchange_order_id") or ""),
                            "shares": shares,
                            "request_exception_retryable": request_exception_failure,
                            "session_refresh": refresh_payload,
                            "reconciled_source": result.get("reconciled_source", ""),
                            **retry_context,
                        }
                    )
                    logger.warning(
                        "BracketExecutor: Phase 1 recovered ambiguous submission via reconciliation  "
                        "asset={} position_id={} attempt={} limit={:.4f} source={} refresh_ok={}",
                        event.asset,
                        position_id,
                        attempt_index + 1,
                        attempt_price,
                        result.get("reconciled_source", "unknown"),
                        refresh_payload.get("ok", False) if refresh_payload else "n/a",
                    )
                else:
                    stepdown_shares = 0.0
                    stepdown_order_id = ""
                    attempt_log.append(
                        {
                            "attempt": attempt_index + 1,
                            "submit_limit_price": attempt_price,
                            "status": "ORDER_FAILED",
                            "error": error_text,
                            **error_details,
                            "retryable": retryable,
                            "request_exception_retryable": request_exception_failure,
                            "session_refresh": refresh_payload,
                            **retry_context,
                        }
                    )
                    if (
                        entry_style == "FOLLOW_TAKER"
                        and not request_exception_failure
                        and self._should_retry_follow_taker_failure(error=error_text)
                    ):
                        stepdown_shares = self._phase1_stepdown_size(shares, min_shares)
                    if stepdown_shares > 0:
                        logger.info(
                            "BracketExecutor: Phase 1 retrying same-cycle with smaller block  "
                            "asset={} position_id={} attempt={} full_shares={:.3f} fallback_shares={:.3f} limit={:.4f}",
                            event.asset,
                            position_id,
                            attempt_index + 1,
                            shares,
                            stepdown_shares,
                            attempt_price,
                        )
                        try:
                            stepdown_result = await self._client.place_buy_order(
                                token_id=momentum_token_id,
                                price=attempt_price,
                                size=stepdown_shares,
                                entry_style=entry_style,
                                client_order_id=position_id,
                            )
                            stepdown_order_id = str(stepdown_result.get("exchange_order_id") or "")
                            filled, fill_price, fill_payload = await self._confirm_follow_taker_fill(
                                order_result=stepdown_result,
                                order_id=stepdown_order_id,
                                expected_size=stepdown_shares,
                                fallback_price=attempt_price,
                            )
                            attempt_log.append(
                                {
                                    "attempt": attempt_index + 1,
                                    "submit_limit_price": attempt_price,
                                    "order_id": stepdown_order_id,
                                    "status": "SIZE_STEPDOWN_FILLED" if filled else "SIZE_STEPDOWN_NOT_FILLED",
                                    "shares": stepdown_shares,
                                    "fill_payload": fill_payload,
                                    "stepdown": True,
                                    **retry_context,
                                }
                            )
                            if filled:
                                result = stepdown_result
                                order_id = stepdown_order_id
                                shares = stepdown_shares
                                phase1_filled = True
                                logger.info(
                                    "BracketExecutor: Phase 1 smaller-block fallback FILLED  "
                                    "asset={} position_id={} shares={:.3f} fill_price={:.4f}",
                                    event.asset,
                                    position_id,
                                    shares,
                                    fill_price,
                                )
                                break
                        except Exception as step_exc:
                            step_error_text = str(step_exc)
                            step_error_details = self._exception_diagnostics(step_exc)
                            attempt_log.append(
                                {
                                    "attempt": attempt_index + 1,
                                    "submit_limit_price": attempt_price,
                                    "order_id": stepdown_order_id,
                                    "status": "SIZE_STEPDOWN_FAILED",
                                    "error": step_error_text,
                                    "shares": stepdown_shares,
                                    "stepdown": True,
                                    **step_error_details,
                                    **retry_context,
                                }
                            )
                            logger.info(
                                "BracketExecutor: Phase 1 smaller-block fallback failed  "
                                "asset={} position_id={} attempt={} error={}",
                                event.asset,
                                position_id,
                                attempt_index + 1,
                                step_error_text,
                            )
                    if retryable:
                        logger.info(
                            "BracketExecutor: Phase 1 retrying after order failure  asset={} "
                            "position_id={} attempt={} limit={:.4f} error={} "
                            "exception_source={} cause_source={} refresh_ok={}",
                            event.asset,
                            position_id,
                            attempt_index + 1,
                            attempt_price,
                            error_text,
                            error_details["exception_source"],
                            error_details["cause_source"] or "-",
                            refresh_payload.get("ok", False) if refresh_payload else "n/a",
                        )
                        if retry_delay > 0 and not request_exception_failure:
                            await asyncio.sleep(retry_delay)
                        continue

                    logger.error("BracketExecutor: Phase 1 FAILED — {}", error_text)
                    self._audit({
                        "type": "PHASE1_ORDER_FAILED",
                        "position_id": position_id,
                        "event_id": event.event_id,
                        "asset": event.asset,
                        "entry_price": attempt_price,
                        "shares": shares,
                        "error": error_text,
                        **error_details,
                        "attempt_log": attempt_log,
                    })
                    self._cache_signal_attempt_summary(
                        event=event,
                        position_id=position_id,
                        phase="PHASE1_ORDER_FAILED",
                        shares=shares,
                        requested_price=attempt_price,
                    )
                    return False

            order_id = result.get("exchange_order_id", "")
            raw_status = str(result.get("status") or "").upper()
            logger.info(
                "BracketExecutor: Phase 1 placed  order_id={}  raw_status={} attempt={}",
                order_id, raw_status, attempt_index + 1,
            )

            # FOLLOW_TAKER = FOK. Submission success is not enough; explicitly
            # confirm that the order filled before we credit the position.
            if entry_style == "FOLLOW_TAKER":
                filled, fill_price, fill_payload = await self._confirm_follow_taker_fill(
                    order_result=result,
                    order_id=order_id,
                    expected_size=shares,
                    fallback_price=attempt_price,
                )
                if not filled:
                    attempt_status = self._normalized_status(fill_payload)
                    attempt_log.append(
                        {
                            "attempt": attempt_index + 1,
                            "submit_limit_price": attempt_price,
                            "order_id": order_id,
                            "status": attempt_status,
                            "shares": shares,
                            "fill_payload": fill_payload,
                            **retry_context,
                        }
                    )
                    if (
                        attempt_index < retry_budget
                        and self._should_retry_follow_taker_failure(
                            status=attempt_status,
                            error=str(fill_payload.get("error") or ""),
                        )
                    ):
                        logger.info(
                            "BracketExecutor: Phase 1 retrying after non-fill  asset={} "
                            "position_id={} attempt={} limit={:.4f} status={}",
                            event.asset,
                            position_id,
                            attempt_index + 1,
                            attempt_price,
                            attempt_status,
                        )
                        if retry_delay > 0:
                            await asyncio.sleep(retry_delay)
                        continue

                    logger.warning(
                        "BracketExecutor: Phase 1 not filled after submission  "
                        "asset={} status={} order_id={} position_id={}",
                        event.asset,
                        attempt_status,
                        order_id,
                        position_id,
                    )
                    self._audit({
                        "type": "PHASE1_NOT_FILLED",
                        "position_id": position_id,
                        "event_id": event.event_id,
                        "asset": event.asset,
                        "signal_price": signal_price,
                        "submit_limit_price": attempt_price,
                        "order_id": order_id,
                        "shares": shares,
                        "status": attempt_status,
                        "fill_payload": fill_payload,
                        "attempt_log": attempt_log,
                    })
                    self._cache_signal_attempt_summary(
                        event=event,
                        position_id=position_id,
                        phase="PHASE1_NOT_FILLED",
                        shares=shares,
                        requested_price=attempt_price,
                    )
                    return False

                entry_price = attempt_price
                phase1_filled = True
                # Use the actual fill size reported by the exchange — Polymarket
                # may give price improvement (fill at a better price) which results
                # in MORE shares than submitted.  If we don't capture this, we sell
                # fewer shares than we hold and leave a residual on every exit.
                actual_fill_size = self._reported_filled_size(fill_payload, shares)
                if actual_fill_size > 1e-6:
                    shares = actual_fill_size
                break
            break

        if result is None or not phase1_filled:
            last_attempt = attempt_log[-1] if attempt_log else {}
            self._audit({
                "type": "PHASE1_NOT_FILLED",
                "position_id": position_id,
                "event_id": event.event_id,
                "asset": event.asset,
                "signal_price": signal_price,
                "submit_limit_price": entry_price,
                "code_path_ms": round((fok_submit_ts - signal_enter_ts) * 1000, 1) if fok_submit_ts > 0 else None,
                "status": str(last_attempt.get("status") or "RETRY_SKIPPED"),
                "shares": shares,
                "fill_payload": fill_payload,
                "attempt_log": attempt_log,
            })
            self._cache_signal_attempt_summary(
                event=event,
                position_id=position_id,
                phase="PHASE1_NOT_FILLED",
                shares=shares,
                requested_price=entry_price,
            )
            return False

        # ── Record position ───────────────────────────────────────────────
        pos = BracketPosition(
            position_id=position_id,
            event_id=event.event_id,
            asset=event.asset,
            window_ts=event.window_open_ts,
            window_close_ts=event.window_close_ts,
            momentum_side=event.momentum_side,
            entry_model=event.entry_model,
            signal_price=signal_price,
            p1_token_id=momentum_token_id,
            p1_initial_shares=shares,
            p1_price=entry_price,
            p1_shares=shares,
            p1_notional_usd=round(entry_price * shares, 4),
            p1_order_id=order_id,
            p2_token_id=opposite_token_id,
            signal_minutes_remaining=round(float(event.minutes_remaining or 0.0), 2),
        )
        self._filter_stats["EXECUTED"] = self._filter_stats.get("EXECUTED", 0) + 1

        if entry_style == "FOLLOW_TAKER":
            pos.phase = BracketPhase.PHASE1_FILLED
            pos.p1_fill_price = fill_price
            pos.p1_filled_at = time.time()
            pos.p1_notional_usd = round(pos.p1_fill_price * shares, 4)
            await self._prime_token_sell_readiness(pos.p1_token_id)
            logger.info(
                "BracketExecutor: Phase 1 FILLED (FOLLOW_TAKER)  "
                "asset={}  fill_price={:.4f}  signal_price={:.4f} "
                "submit_limit={:.4f} shares={:.3f}  position_id={}",
                event.asset, pos.p1_fill_price, signal_price, entry_price, shares, position_id,
            )
            self._audit({
                "type": "PHASE1_FILLED",
                "position_id": position_id,
                "event_id": event.event_id,
                "asset": event.asset,
                "fill_price": pos.p1_fill_price,
                "signal_price": signal_price,
                "submit_limit_price": entry_price,
                "fill_vs_signal_slippage": round(pos.p1_fill_price - signal_price, 4),
                "code_path_ms": round((fok_submit_ts - signal_enter_ts) * 1000, 1),
                "shares": shares,
                "style": "FOLLOW_TAKER",
                "execution_mode": self.execution_mode,
                "attempt_log": attempt_log,
            })
        # PASSIVE_LIMIT: stays PHASE1_PENDING; tick() polls for fill.

        self._positions[position_id] = pos
        self._window_entry_count[window_key] = self._window_entry_count.get(window_key, 0) + 1

        self._audit({
            "type": "PHASE1_ORDER_PLACED",
            "position_id": position_id,
            "event_id": event.event_id,
            "asset": event.asset,
            "momentum_side": event.momentum_side,
            "entry_style": entry_style,
            "p1_token_id": momentum_token_id,
            "signal_price": signal_price,
            "p1_price": entry_price,
            "p1_shares": shares,
            "p1_order_id": order_id,
            "window_ts": event.window_open_ts,
            "window_close_ts": event.window_close_ts,
            "execution_mode": self.execution_mode,
        })

        # ── Immediate Phase 2 pre-placement ──────────────────────────────
        # When phase2_immediate_resting_enabled=True, post a GTC resting buy at
        # the profitable_y_ceiling immediately after Phase 1 fills — instead of
        # waiting for the arm/breach/reclaim sequence.
        #
        # P1 protection while resting order is live:
        #   - Crossback stop fires if P1 drops crossback_stop_buffer below entry
        #     → cancels resting P2, then sells P1 at current bid (early exit).
        #   - Hard exit fires at hard_exit_stop_price as the final backstop.
        #
        # If P2 never fills (opposite side stays above the ceiling all window),
        # the resting order is cancelled at window close and P1 settles normally.
        if (
            pos.phase == BracketPhase.PHASE1_FILLED
            and self._cfg.phase2_enabled
            and bool(getattr(self._cfg, "phase2_immediate_resting_enabled", False))
            and not pos.hard_exit_reason
            and pos.p2_token_id
        ):
            _p2_max_entry = float(getattr(self._cfg, "phase2_max_entry_price", 0.0) or 0.0)
            _p2_entry_ok  = _p2_max_entry <= 0 or (pos.p1_fill_price or pos.p1_price) < _p2_max_entry
            if _p2_entry_ok:
                _x_cost     = pos.p1_fill_price or pos.p1_price
                _min_locked = float(getattr(self._cfg, "phase2_min_locked_profit_per_share", 0.0) or 0.0)
                _y_ceil     = max_profitable_opposite_price(
                    _x_cost, min_net_margin=_min_locked, category="crypto price"
                )
                if _y_ceil > 0:
                    logger.info(
                        "BracketExecutor: immediate Phase 2 pre-placement  "
                        "asset={}  x_cost={:.4f}  y_ceil={:.4f}  position_id={}",
                        pos.asset, _x_cost, _y_ceil, pos.position_id,
                    )
                    await self._post_phase2_resting_order(pos, _y_ceil)
                    if pos.phase == BracketPhase.PHASE2_PENDING:
                        pos.p2_immediate_placement = True

        return True

    def _cache_signal_attempt_summary(
        self,
        *,
        event: BracketSignalEvent,
        position_id: str,
        phase: str,
        shares: float,
        requested_price: float,
    ) -> None:
        """
        Cache a compact per-window summary even when Phase 1 never fills.

        Without this, the report falls back to the optimistic signal snapshot
        and can over-credit shadow/live windows where the executor correctly
        rejected the order as unfilled.
        """
        self._closed_window_summaries[(event.window_open_ts, event.asset)] = {
            "execution_mode": self.execution_mode,
            "position_id": position_id,
            "event_id": event.event_id,
            "asset": event.asset,
            "window_ts": event.window_open_ts,
            "phase": phase,
            "signal_side": event.momentum_side,
            "signal_price": event.momentum_price,
            "signal_entry_model": event.entry_model,
            "phase1_filled": False,
            "phase2_filled": False,
            "hard_exited": False,
            "hard_exit_reason": "",
            "hard_exit_fill_price": 0.0,
            "cancelled": phase in {"PHASE1_NOT_FILLED", "CANCELLED"},
            "actual_pnl_usd": 0.0,
            "p1_shares": shares,
            "p1_fill_price": 0.0,
            "p1_requested_price": requested_price,
            "p2_fill_price": 0.0,
            "safe_opposite_price": 0.0,
            "min_opposite_price": 999.0,
        }

    # ================================================================== #
    # Per-poll hook — Phase 1 fill polling + Phase 2 trigger
    # ================================================================== #

    async def tick(
        self,
        asset: str,
        yes_ask: float,
        no_ask: float,
        *,
        yes_bid: float = 0.0,
        no_bid: float = 0.0,
    ) -> None:
        """
        Called every poll cycle (~1 s) per asset.

          PHASE1_PENDING → poll CLOB for fill (PASSIVE_LIMIT only)
          PHASE1_FILLED  → check hard exit first, then Phase 2 if still open
        """
        for pos in list(self._positions.values()):
            if pos.asset != asset:
                continue
            if pos.phase == BracketPhase.PHASE1_PENDING:
                await self._poll_phase1_fill(pos)
            elif pos.phase == BracketPhase.PHASE1_FILLED:
                # Update running peak of momentum-side ask since fill.
                _momentum_ask = yes_ask if pos.momentum_side == "YES" else no_ask
                if _momentum_ask > 0 and _momentum_ask > pos.peak_momentum_price:
                    pos.peak_momentum_price = _momentum_ask

                # Layer 1: Shallow reversal sell — armed but never tightened, price
                # reversed from peak.  Fires before hard exit (at a better price).
                await self._check_shallow_reversal_sell(pos, yes_ask, no_ask, yes_bid=yes_bid, no_bid=no_bid)
                if pos.phase != BracketPhase.PHASE1_FILLED:
                    continue

                # Layer 3: Pre-arm crossback stop — never armed, price drifted below
                # entry by the configured buffer.  Cuts loss before hard-exit level.
                await self._check_crossback_stop(pos, yes_ask, no_ask, yes_bid=yes_bid, no_bid=no_bid)
                if pos.phase != BracketPhase.PHASE1_FILLED:
                    continue

                # Layer 4: Hard exit — existing last-resort stop (50c or final window).
                await self._check_hard_exit(pos, yes_ask, no_ask, yes_bid=yes_bid, no_bid=no_bid)
                # phase2_max_entry_price: if set, skip Phase 2 for high-entry scalp trades.
                # High entries (e.g. 0.62-0.65) have thin P2 margin; shallow reversal exits
                # them quickly for a small profit without needing a bracket hedge.
                _p2_max_entry = float(getattr(self._cfg, "phase2_max_entry_price", 0.0) or 0.0)
                _p2_entry_ok  = _p2_max_entry <= 0 or (pos.p1_fill_price or pos.p1_price) < _p2_max_entry
                if pos.phase == BracketPhase.PHASE1_FILLED and self._cfg.phase2_enabled and _p2_entry_ok and not pos.hard_exit_reason and not pos.early_exit_partial_reason:
                    await self._check_phase2(pos, yes_ask, no_ask)

            elif pos.phase == BracketPhase.PHASE2_PENDING and pos.p2_resting_order_id:
                # Resting Phase 2 order is live: poll fill status each tick.
                await self._poll_phase2_resting_order(pos)
                if pos.phase == BracketPhase.PHASE2_PENDING:
                    # For immediately-placed pre-hedges: also run crossback and shallow
                    # reversal stops so P1 is protected if the opposite side never
                    # reaches the profitable ceiling before P1 reverses.
                    # Both methods cancel the resting order before selling P1.
                    if pos.p2_immediate_placement:
                        await self._check_shallow_reversal_sell(
                            pos, yes_ask, no_ask, yes_bid=yes_bid, no_bid=no_bid
                        )
                        if pos.phase == BracketPhase.PHASE2_PENDING:
                            await self._check_crossback_stop(
                                pos, yes_ask, no_ask, yes_bid=yes_bid, no_bid=no_bid
                            )
                if pos.phase == BracketPhase.PHASE2_PENDING:
                    # Hard exit: stop hit cancels P2 and falls through to P1 sell.
                    await self._check_hard_exit(pos, yes_ask, no_ask, yes_bid=yes_bid, no_bid=no_bid)

    # ── Hard exit — cut losses mid-window ────────────────────────────────

    async def _check_hard_exit(
        self,
        pos: BracketPosition,
        yes_ask: float,
        no_ask: float,
        *,
        yes_bid: float = 0.0,
        no_bid: float = 0.0,
    ) -> None:
        """
        Sell the Phase-1 leg mid-window to cap losses.

        Triggers when either:
          (a) The momentum-side mark drops to hard_exit_stop_price (default 0.50)
              — we paid above 0.50, so the market now thinks we're losing.
          (b) We're in the final hard_exit_final_seconds and still below entry
              — don't hold to binary resolution without a bracket.

        Uses the momentum-side best bid when available, because that's the
        executable sell-side price. Falls back to ask only if bid data is
        unavailable.
        """
        if pos.phase == BracketPhase.HARD_EXITED:
            return

        # If a resting Phase 2 GTC order is live, evaluate stop conditions first.
        # Only cancel the resting order if we'd actually fire hard exit this tick —
        # avoids unnecessary cancels on ticks where stop is not hit.
        if pos.phase == BracketPhase.PHASE2_PENDING and pos.p2_resting_order_id:
            _sellable = yes_bid if pos.momentum_side == "YES" else no_bid
            _ask_fb   = yes_ask if pos.momentum_side == "YES" else no_ask
            _mark     = _sellable if _sellable > 0 else _ask_fb
            _stop     = float(self._cfg.hard_exit_stop_price)
            _secs     = pos.window_close_ts - time.time()
            _entry    = pos.p1_fill_price or pos.p1_price
            _stop_hit = _mark > 0 and _mark <= _stop
            _final    = (
                _secs <= self._cfg.hard_exit_final_seconds
                and _mark > 0
                and _mark < _entry
            )
            if not (_stop_hit or _final):
                return  # resting order is fine — no hard exit needed this tick
            # Stop conditions are met: cancel resting order, then fall through
            # to the normal hard exit sell as if we're back to PHASE1_FILLED.
            logger.info(
                "BracketExecutor: hard exit cancelling resting P2 order  "
                "asset={}  order_id={}  mark={:.4f}  stop={:.4f}  position_id={}",
                pos.asset, pos.p2_resting_order_id, _mark, _stop, pos.position_id,
            )
            await self._cancel_resting_p2_and_reconcile(pos, "hard_exit")
            if pos.phase == BracketPhase.BRACKET_COMPLETE:
                # Race: P2 filled just before our cancel — bracket locked, skip hard exit.
                return

        now_ts = time.time()
        retry_cooldown = float(
            getattr(self._cfg, "hard_exit_retry_cooldown_seconds", 0.0) or 0.0
        )
        if (
            pos.hard_exit_last_attempt_ts > 0
            and retry_cooldown > 0
            and (now_ts - pos.hard_exit_last_attempt_ts) < retry_cooldown
        ):
            return

        sellable_bid = yes_bid if pos.momentum_side == "YES" else no_bid
        ask_fallback = yes_ask if pos.momentum_side == "YES" else no_ask
        mark = sellable_bid if sellable_bid > 0 else ask_fallback
        if mark <= 0:
            return

        entry = pos.p1_fill_price or pos.p1_price
        seconds_to_close = pos.window_close_ts - now_ts
        # Once the window has ended, let settlement own the position. The
        # orderbook can collapse to closeout prices around rollover and should
        # not trigger fresh hard-exit logic.
        if seconds_to_close <= 0:
            return
        seconds_since_fill = max(0.0, now_ts - (pos.p1_filled_at or pos.opened_at))

        hard_exit_stop_price = float(self._cfg.hard_exit_stop_price)
        high_entry_cutoff = float(getattr(self._cfg, "hard_exit_high_entry_price", 0.0) or 0.0)
        high_entry_stop_price = float(
            getattr(self._cfg, "hard_exit_high_entry_stop_price", hard_exit_stop_price) or hard_exit_stop_price
        )
        if high_entry_cutoff > 0 and entry >= high_entry_cutoff:
            hard_exit_stop_price = max(hard_exit_stop_price, high_entry_stop_price)

        stop_trigger_price = hard_exit_stop_price + float(
            getattr(self._cfg, "hard_exit_trigger_buffer_cents", 0.0) or 0.0
        )
        stop_hit = mark <= stop_trigger_price
        final_window_loss = (
            seconds_to_close <= self._cfg.hard_exit_final_seconds
            and mark < entry
        )

        continuation_grace_active = (
            pos.entry_model == "continuation"
            and not (high_entry_cutoff > 0 and entry >= high_entry_cutoff)
            and seconds_since_fill < float(
                getattr(self._cfg, "continuation_hard_exit_grace_seconds", 0.0) or 0.0
            )
        )
        # General post-fill grace: prevents hard exit firing on stale bid prices
        # immediately after a FOK taker fill (before market re-quotes).
        # hard_exit_min_hold_seconds applies to ALL entry models.
        min_hold_active = (
            seconds_since_fill < float(
                getattr(self._cfg, "hard_exit_min_hold_seconds", 0.0) or 0.0
            )
        )
        safe_arm_stop_protection = (
            bool(getattr(self._cfg, "safe_arm_suspend_stop", True))
            and pos.safe_opposite_price > 0
            and not pos.dipped_below_safe_price
        )
        catastrophic_floor = 0.0
        if continuation_grace_active:
            catastrophic_floor = max(
                catastrophic_floor,
                float(getattr(self._cfg, "continuation_catastrophic_stop_price", 0.0) or 0.0),
            )
        if min_hold_active:
            catastrophic_floor = max(
                catastrophic_floor,
                float(getattr(self._cfg, "hard_exit_min_hold_catastrophic_stop", 0.0) or 0.0),
            )
        if safe_arm_stop_protection:
            catastrophic_floor = max(
                catastrophic_floor,
                float(getattr(self._cfg, "safe_arm_catastrophic_stop_price", 0.0) or 0.0),
            )
        catastrophic_stop = catastrophic_floor > 0 and mark <= catastrophic_floor

        any_grace_active = continuation_grace_active or min_hold_active or safe_arm_stop_protection
        if any_grace_active and stop_hit and not catastrophic_stop and not final_window_loss:
            logger.info(
                "BracketExecutor: protected from ordinary hard stop  asset={} mark={:.4f} "
                "entry={:.4f} elapsed={:.1f}s continuation_grace={} min_hold={} safe_arm={} "
                "safe_price={:.4f} catastrophic_floor={:.4f} position_id={}",
                pos.asset,
                mark,
                entry,
                seconds_since_fill,
                continuation_grace_active,
                min_hold_active,
                safe_arm_stop_protection,
                pos.safe_opposite_price,
                catastrophic_floor,
                pos.position_id,
            )
            return

        if not (stop_hit or final_window_loss):
            return

        if final_window_loss and not stop_hit:
            reason = "FINAL_30S_LOSS"
        elif catastrophic_stop and any_grace_active:
            reason = "STOP_CATASTROPHIC"
        else:
            reason = "STOP_50C"
        hard_exit_in_progress = (
            pos.hard_exit_last_attempt_ts > 0 or pos.hard_exit_filled_shares > 0
        )
        pos.hard_exit_last_attempt_ts = now_ts
        pos.hard_exit_reason = reason
        pos.hard_exit_attempted = True
        attempt_prices = self._build_hard_exit_attempt_prices(
            hard_exit_stop_price,
            include_emergency=hard_exit_in_progress,
            mark=mark,
        )
        # Replace fixed ladder with live bid stack — same principle as _sweep_book_sell.
        # Fixed ladders fail when bids sit between rungs (e.g. bids at 0.39 when ladder
        # tries 0.40, 0.38 → both FAK fail).  Live bids guarantee we hit every real buyer.
        # Falls back to fixed ladder silently if order book fetch fails.
        try:
            _ob = await self._get_orderbook_for_retry(pos.p1_token_id)
            if _ob and _ob.bids:
                _emergency_floor = float(
                    getattr(self._cfg, "hard_exit_emergency_min_sell_price", 0.01) or 0.01
                )
                _seen: set[float] = set()
                _live_prices: list[float] = []
                for _lv in sorted(_ob.bids, key=lambda lv: float(lv.price), reverse=True):
                    _p = round(float(_lv.price), 2)
                    if _p >= _emergency_floor and _p not in _seen:
                        _live_prices.append(_p)
                        _seen.add(_p)
                if _live_prices:
                    attempt_prices = _live_prices
                    logger.info(
                        "BracketExecutor: hard exit using live bid stack  asset={}  "
                        "top_bid={:.4f}  levels={}  position_id={}",
                        pos.asset, _live_prices[0], len(_live_prices), pos.position_id,
                    )
        except Exception as _ob_exc:
            logger.warning(
                "BracketExecutor: hard exit order book fetch failed — using fixed ladder  "
                "asset={}  error={}  position_id={}",
                pos.asset, _ob_exc, pos.position_id,
            )
        sell_price = attempt_prices[-1]
        logger.info(
            "BracketExecutor: ⚠ HARD EXIT triggered  "
            "asset={}  reason={}  mark={:.4f}  entry={:.4f}  "
            "trigger_price={:.4f}  attempt_prices={}  seconds_to_close={:.1f}  position_id={}",
            pos.asset, reason, mark, entry, stop_trigger_price, attempt_prices, seconds_to_close, pos.position_id,
        )

        fill_payload: dict[str, object] = {}
        try:
            # Exclude shares already hedged by a partial resting P2 fill —
            # those pairs settle as brackets and must not be sold as
            # directional exposure in a hard exit.
            partial_hedge    = float(pos.p2_partial_filled_shares or 0.0)
            remaining_shares = max(0.0, float(pos.p1_shares) - partial_hedge)
            realized_pnl = float(pos.actual_pnl_usd or 0.0)
            total_exit_shares = float(pos.hard_exit_filled_shares or 0.0)
            weighted_exit_notional = float(pos.hard_exit_fill_price or 0.0) * total_exit_shares
            dust_shares = max(
                float(getattr(self._cfg, "hard_exit_dust_shares", 0.0) or 0.0),
                0.0,
            )
            last_error: Exception | None = None
            visible_position_remaining: float | None = None

            ensure_allowance = getattr(self._client, "ensure_token_sell_allowance", None)
            if callable(ensure_allowance):
                try:
                    await ensure_allowance(pos.p1_token_id)
                except Exception as exc:
                    logger.warning(
                        "BracketExecutor: token sell allowance refresh failed  asset={} "
                        "token={} error={} position_id={}",
                        pos.asset,
                        pos.p1_token_id,
                        exc,
                        pos.position_id,
                    )

            for idx, attempt_price in enumerate(attempt_prices):
                if remaining_shares <= 1e-6:
                    break

                if visible_position_remaining is None:
                    visible_position_remaining = await self._available_token_position_shares(
                        pos.p1_token_id
                    )
                visible_position_shares = visible_position_remaining
                sell_target_shares = remaining_shares
                if visible_position_shares is not None:
                    sell_target_shares = min(remaining_shares, visible_position_shares)
                    if sell_target_shares <= 1e-6:
                        # Token is in the positions API but balance shows 0 —
                        # the buy settled at the CLOB but the wallet credit is
                        # still propagating.  Wait for it instead of breaking
                        # immediately; without this wait, every retry attempt
                        # breaks here and the position rides to full loss.
                        logger.warning(
                            "BracketExecutor: hard exit token balance zero — waiting for credit  "
                            "asset={} reason={} remaining={:.3f} visible_position={:.3f} position_id={}",
                            pos.asset,
                            reason,
                            remaining_shares,
                            visible_position_shares,
                            pos.position_id,
                        )
                        waited_shares = await self._wait_for_visible_token_position(
                            pos.p1_token_id,
                            min_shares=remaining_shares,
                        )
                        if waited_shares is not None and waited_shares > 1e-6:
                            visible_position_remaining = waited_shares
                            sell_target_shares = min(remaining_shares, waited_shares)
                        elif float(pos.p1_fill_price or 0.0) > 0:
                            # Balance still zero after wait, but Phase 1 fill is confirmed.
                            # Don't break — fall through with remaining_shares and let the
                            # exchange be the authority on whether the tokens exist.
                            # Breaking here is what caused positions to ride to full settlement
                            # loss: every tick broke immediately, zero sell orders ever placed.
                            sell_target_shares = remaining_shares
                            logger.warning(
                                "BracketExecutor: hard exit balance still zero after wait — "
                                "proceeding blind on confirmed fill  "
                                "asset={} reason={} remaining={:.3f} position_id={}",
                                pos.asset,
                                reason,
                                remaining_shares,
                                pos.position_id,
                            )
                        else:
                            last_error = RuntimeError(
                                "hard exit token balance unavailable after visibility wait"
                            )
                            logger.warning(
                                "BracketExecutor: hard exit token still not spendable after wait  "
                                "asset={} reason={} position_id={}",
                                pos.asset,
                                reason,
                                pos.position_id,
                            )
                            break

                sell_context = await self._marketable_book_context(
                    token_id=pos.p1_token_id,
                    limit_price=attempt_price,
                    shares=sell_target_shares,
                    side="SELL",
                )
                executable_shares = self._round_shares(
                    min(
                        sell_target_shares,
                        float(sell_context.get("executable_shares") or 0.0),
                    )
                )
                if executable_shares <= 1e-6:
                    # The stop trigger stream can still be fresher than a
                    # follow-up orderbook fetch. If we already know the token
                    # position is visible/spendable, send a partial-capable
                    # sell anyway and let the exchange fill whatever is truly
                    # executable instead of silently riding to settlement.
                    #
                    # Also bypass when visible_position_shares is None (API
                    # hasn't propagated the balance yet) but we have a confirmed
                    # Phase 1 fill — the exchange is the authoritative source for
                    # whether we hold the token; not the positions API.  Without
                    # this bypass, a propagation delay causes EVERY ladder price
                    # to be skipped and the position rides to full settlement loss.
                    confirmed_fill = float(pos.p1_fill_price or 0.0) > 0 and sell_target_shares > 1e-6
                    if (visible_position_shares is not None and sell_target_shares > 1e-6) or confirmed_fill:
                        executable_shares = self._round_shares(sell_target_shares)
                        logger.warning(
                            "BracketExecutor: hard exit proceeding without prechecked depth  "
                            "asset={} reason={} attempt_price={:.4f} visible_position={} "
                            "confirmed_fill={} best_bid_hint={:.4f} position_id={}",
                            pos.asset,
                            reason,
                            attempt_price,
                            visible_position_shares,
                            confirmed_fill,
                            float(sell_context.get("best_price") or 0.0),
                            pos.position_id,
                        )
                    else:
                        last_error = RuntimeError(
                            f"hard exit no marketable depth at {attempt_price:.3f}"
                        )
                        continue

                result: dict[str, Any] | None = None
                step_lower_after_no_match = False
                for sell_attempt in range(2):
                    try:
                        result = await self._client.place_sell_order(
                            token_id=pos.p1_token_id,
                            price=attempt_price,
                            size=executable_shares,
                            entry_style="FOLLOW_TAKER_PARTIAL",
                            client_order_id=f"{pos.position_id}-hard-exit-{idx + 1}",
                        )
                        break
                    except Exception as exc:
                        if sell_attempt == 0 and self._is_allowance_failure(str(exc)):
                            if callable(ensure_allowance):
                                try:
                                    await ensure_allowance(pos.p1_token_id)
                                except Exception as refresh_exc:
                                    logger.warning(
                                        "BracketExecutor: token sell allowance retry failed  asset={} "
                                        "token={} error={} position_id={}",
                                        pos.asset,
                                        pos.p1_token_id,
                                        refresh_exc,
                                        pos.position_id,
                                    )
                            refresh_order_session = getattr(self._client, "refresh_live_order_session", None)
                            if callable(refresh_order_session):
                                try:
                                    await refresh_order_session()
                                except Exception as refresh_exc:
                                    logger.warning(
                                        "BracketExecutor: hard-exit session refresh failed  asset={} "
                                        "error={} position_id={}",
                                        pos.asset,
                                        refresh_exc,
                                        pos.position_id,
                                    )
                            refreshed_visible_shares = await self._wait_for_visible_token_position(
                                pos.p1_token_id,
                                min_shares=min(executable_shares, remaining_shares),
                            )
                            if refreshed_visible_shares is None or refreshed_visible_shares <= 1e-6:
                                # Balance API still doesn't show the token, but if Phase 1
                                # fill is confirmed the allowance refresh may have succeeded
                                # even though the positions API is lagging.  Retry the sell
                                # blind — the exchange is authoritative; breaking here is
                                # what caused positions to bleed to full settlement loss.
                                if float(pos.p1_fill_price or 0.0) > 0:
                                    logger.warning(
                                        "BracketExecutor: hard exit balance invisible after refresh — "
                                        "retrying sell blind on confirmed fill  "
                                        "asset={} reason={} attempt_price={:.4f} position_id={}",
                                        pos.asset, reason, attempt_price, pos.position_id,
                                    )
                                    executable_shares = self._round_shares(remaining_shares)
                                    await asyncio.sleep(0.1)
                                    continue
                                last_error = RuntimeError(
                                    "hard exit token balance unavailable after allowance refresh"
                                )
                                break
                            visible_position_remaining = refreshed_visible_shares
                            executable_shares = self._round_shares(
                                min(executable_shares, refreshed_visible_shares)
                            )
                            if executable_shares <= 1e-6:
                                last_error = RuntimeError(
                                    "hard exit token balance unavailable after allowance refresh"
                                )
                                break
                            await asyncio.sleep(0.05)
                            continue
                        if self._is_fak_no_match_failure(str(exc)):
                            last_error = RuntimeError(
                                f"hard exit no match at {attempt_price:.3f}: {exc}"
                            )
                            step_lower_after_no_match = True
                            break
                        raise
                if result is None:
                    if step_lower_after_no_match:
                        if idx + 1 < len(attempt_prices):
                            logger.warning(
                                "BracketExecutor: hard exit no-match stepping lower  asset={} "
                                "reason={} attempt_price={:.4f} next_price={:.4f} remaining={:.3f} "
                                "position_id={}",
                                pos.asset,
                                reason,
                                attempt_price,
                                attempt_prices[idx + 1],
                                remaining_shares,
                                pos.position_id,
                            )
                            continue
                        raise last_error or RuntimeError("hard exit no match at floor")
                    raise last_error or RuntimeError("hard exit order placement returned no result")
                order_id = str(result.get("exchange_order_id") or "")
                if order_id:
                    pos.hard_exit_order_ids.append(order_id)
                filled, fill_price, fill_payload = await self._confirm_follow_taker_fill(
                    order_result=result,
                    order_id=order_id,
                    expected_size=executable_shares,
                    fallback_price=attempt_price,
                    allow_partial=True,
                )
                sell_price = attempt_price

                if filled:
                    filled_size = self._reported_filled_size(fill_payload, executable_shares)
                    entry_cost = entry * (1.0 + taker_fee(entry, category="crypto price"))
                    exit_proceeds = fill_price * (1.0 - taker_fee(fill_price, category="crypto price"))
                    chunk_pnl = round((exit_proceeds - entry_cost) * filled_size, 4)
                    realized_pnl = round(realized_pnl + chunk_pnl, 4)
                    remaining_shares = round(max(0.0, remaining_shares - filled_size), 6)
                    total_exit_shares = round(total_exit_shares + filled_size, 6)
                    weighted_exit_notional += fill_price * filled_size
                    if visible_position_remaining is not None:
                        visible_position_remaining = round(
                            max(0.0, visible_position_remaining - filled_size), 6
                        )
                    pos.p1_shares = remaining_shares
                    pos.hard_exit_filled_shares = total_exit_shares
                    pos.hard_exit_fill_price = round(weighted_exit_notional / total_exit_shares, 6)
                    pos.actual_pnl_usd = realized_pnl
                    logger.info(
                        "BracketExecutor: hard exit partial fill  asset={} reason={} "
                        "attempt_price={:.4f} fill_price={:.4f} filled={:.3f} remaining={:.3f} "
                        "position_id={}",
                        pos.asset,
                        reason,
                        attempt_price,
                        fill_price,
                        filled_size,
                        remaining_shares,
                        pos.position_id,
                    )
                    if remaining_shares <= dust_shares + 1e-6:
                        if remaining_shares > 1e-6:
                            logger.info(
                                "BracketExecutor: hard exit residual treated as dust  asset={} "
                                "reason={} residual={:.3f} dust_limit={:.3f} position_id={}",
                                pos.asset,
                                reason,
                                remaining_shares,
                                dust_shares,
                                pos.position_id,
                            )
                        remaining_shares = 0.0
                        pos.p1_shares = 0.0

                if remaining_shares <= 1e-6:
                    pos.phase = BracketPhase.HARD_EXITED
                    pos.closed_at = time.time()
                    pos.hard_exit_attempted = True
                    logger.info(
                        "BracketExecutor: HARD EXIT filled  "
                        "asset={}  avg_fill_price={:.4f}  reason={}  pnl=${:.4f}  position_id={}",
                        pos.asset,
                        pos.hard_exit_fill_price,
                        reason,
                        pos.actual_pnl_usd,
                        pos.position_id,
                    )
                    break

                last_error = RuntimeError(
                    f"hard exit remaining={remaining_shares:.3f} status={self._normalized_status(fill_payload)}"
                )
                if idx + 1 < len(attempt_prices):
                    logger.warning(
                        "BracketExecutor: hard exit retrying lower  asset={} reason={} "
                        "attempt_price={:.4f} next_price={:.4f} remaining={:.3f} position_id={}",
                        pos.asset,
                        reason,
                        attempt_price,
                        attempt_prices[idx + 1],
                        remaining_shares,
                        pos.position_id,
                    )

            if remaining_shares > 1e-6:
                raise last_error or RuntimeError("hard exit not filled")
        except Exception as exc:
            logger.error(
                "BracketExecutor: HARD EXIT sell FAILED — will retry next tick  "
                "asset={}  error={}  position_id={}",
                pos.asset, exc, pos.position_id,
            )
            # Reset the attempt timestamp so the retry cooldown check doesn't
            # block the next attempt.  The hard_exit_reason remains set so that
            # Layer 1/3 (crossback / shallow reversal) are suppressed — the
            # hard exit is the only path out until it succeeds.
            pos.hard_exit_last_attempt_ts = 0.0

        self._audit({
            "type": "HARD_EXIT",
            "position_id": pos.position_id,
            "asset": pos.asset,
            "reason": reason,
            "mark": mark,
            "trigger_price": stop_trigger_price,
            "attempted_sell_prices": attempt_prices,
            "sell_price": sell_price,
            "fill_price": pos.hard_exit_fill_price,
            "entry_price": entry,
            "actual_pnl_usd": pos.actual_pnl_usd,
            "phase_after": pos.phase.value,
            "execution_mode": self.execution_mode,
        })

    # ── Phase 1 fill polling (PASSIVE_LIMIT only) ────────────────────────

    async def _poll_phase1_fill(self, pos: BracketPosition) -> None:
        """
        Poll the CLOB for Phase 1 fill status.  Throttled to every 5 ticks
        (~5 s) to avoid rate-limiting.  Not used for FOLLOW_TAKER positions
        (they are already PHASE1_FILLED by the time they leave on_signal).
        """
        if not pos.p1_order_id:
            return

        pos.fill_check_attempts += 1
        if pos.fill_check_attempts % 5 != 1:
            return   # skip this tick

        try:
            status = await self._client.get_order_status(pos.p1_order_id)
        except Exception as exc:
            logger.debug("BracketExecutor: P1 fill poll error (retry later): {}", exc)
            return

        raw_state = str(status.get("status") or status.get("state") or "").upper()
        # FIX #4: get_order_status() normalises to "average_fill_price"
        fill_price = float(status.get("average_fill_price") or 0.0)

        if raw_state in ("FILLED", "MATCHED"):
            pos.phase = BracketPhase.PHASE1_FILLED
            pos.p1_fill_price = fill_price or pos.p1_price
            pos.p1_filled_at = time.time()
            logger.info(
                "BracketExecutor: Phase 1 FILLED (poll)  asset={}  "
                "fill_price={:.4f}  position_id={}",
                pos.asset, pos.p1_fill_price, pos.position_id,
            )
            self._audit({
                "type": "PHASE1_FILLED",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "fill_price": pos.p1_fill_price,
                "style": "PASSIVE_LIMIT",
            })
        elif raw_state in ("CANCELLED", "EXPIRED", "FAILED"):
            pos.phase = BracketPhase.CANCELLED
            logger.warning(
                "BracketExecutor: Phase 1 order {} asset={} order_id={}",
                raw_state, pos.asset, pos.p1_order_id,
            )
            self._audit({
                "type": f"PHASE1_{raw_state}",
                "position_id": pos.position_id,
                "asset": pos.asset,
            })

    # ── Layer 1: Shallow reversal sell ───────────────────────────────────

    async def _check_shallow_reversal_sell(
        self,
        pos: BracketPosition,
        yes_ask: float,
        no_ask: float,
        *,
        yes_bid: float = 0.0,
        no_bid: float = 0.0,
    ) -> None:
        """
        Sell the Phase-1 leg when the position armed Phase 2 (price moved in our
        favour) but never reached the deep target_y level (phase2_tightened is
        False), and the momentum price has since reversed at least
        shallow_reversal_drop_threshold cents from its peak.

        Data shows 3/3 "armed-but-not-tightened" positions hard-exited (100%).
        Selling on reversal here captures a small profit instead of waiting for
        the 0.50 hard exit.  Phase 2 bracket is NOT attempted for these positions
        because the margin is too thin (< 0.003 net margin at arm time).

        This runs before _check_hard_exit so it fires at a better price.
        The hard exit remains as the backstop if this sell fails.
        """
        # Also active when an immediately-placed resting P2 order is live
        # (same guard as crossback stop — cancel resting order then sell P1).
        _immediate_p2_pending = (
            pos.phase == BracketPhase.PHASE2_PENDING
            and pos.p2_immediate_placement
            and bool(pos.p2_resting_order_id)
        )
        if pos.phase != BracketPhase.PHASE1_FILLED and not _immediate_p2_pending:
            return
        if pos.hard_exit_reason or pos.early_exit_partial_reason:
            return
        # Only fires when armed (price moved our way) but NOT tightened (shallow move).
        # With immediate placement safe_opposite_price = 0, so this method won't fire
        # for those positions (crossback handles them instead).
        if pos.safe_opposite_price <= 0:
            return
        if pos.phase2_tightened:
            return

        threshold = float(
            getattr(self._cfg, "shallow_reversal_drop_threshold", 0.02) or 0.02
        )
        momentum_ask = yes_ask if pos.momentum_side == "YES" else no_ask
        if momentum_ask <= 0 or pos.peak_momentum_price <= 0:
            return
        if momentum_ask > pos.peak_momentum_price - threshold:
            return  # reversal not confirmed yet

        # Shallow reversal uses its own short grace (same crossback_min_hold_seconds)
        # — just enough to avoid the spike-then-drop noise right after a taker fill.
        # Does NOT inherit hard_exit_min_hold_seconds (45s); a reversal must be
        # acted on within seconds of being confirmed, not blocked for a full minute.
        seconds_since_fill = time.time() - (pos.p1_filled_at or pos.opened_at)
        crossback_hold = float(getattr(self._cfg, "crossback_min_hold_seconds", 1.0) or 1.0)
        effective_min_hold = max(0.5, crossback_hold)  # absolute floor: 0.5s (race condition safety only)
        catastrophic_floor = float(getattr(self._cfg, "hard_exit_min_hold_catastrophic_stop", 0.0) or 0.0)
        if seconds_since_fill < effective_min_hold:
            if catastrophic_floor <= 0 or momentum_ask > catastrophic_floor:
                return  # inside tiny grace — wait for confirmed reversal

        # Cancel resting P2 order (if any) before selling P1.
        if pos.p2_resting_order_id:
            await self._cancel_resting_p2_and_reconcile(pos, "shallow_reversal")
            if pos.phase == BracketPhase.BRACKET_COMPLETE:
                return  # race: P2 filled just before cancel — bracket locked, skip exit

        sellable_bid = yes_bid if pos.momentum_side == "YES" else no_bid
        start_price = round(sellable_bid if sellable_bid > 0 else max(0.01, momentum_ask - 0.02), 2)

        entry = pos.p1_fill_price or pos.p1_price
        logger.info(
            "BracketExecutor: ▶ Shallow reversal sell  asset={}  entry={:.4f}  "
            "peak={:.4f}  now={:.4f}  drop={:.4f}  start_price={:.4f}  position_id={}",
            pos.asset, entry, pos.peak_momentum_price, momentum_ask,
            pos.peak_momentum_price - momentum_ask, start_price, pos.position_id,
        )

        # Lightweight sell-readiness: refresh token allowance before attempting.
        ensure_allowance = getattr(self._client, "ensure_token_sell_allowance", None)
        if callable(ensure_allowance):
            try:
                await ensure_allowance(pos.p1_token_id)
            except Exception as exc:
                logger.warning(
                    "BracketExecutor: shallow reversal allowance refresh failed — "
                    "proceeding anyway  asset={}  token={}  error={}  position_id={}",
                    pos.asset, pos.p1_token_id, exc, pos.position_id,
                )

        dust_shares = float(getattr(self._cfg, "hard_exit_dust_shares", 0.5))

        # Sweep the live bid stack — same approach as crossback stop.
        filled_shares, fill_price_avg, remaining_shares = await self._sweep_book_sell(
            token_id=pos.p1_token_id,
            shares=pos.p1_shares,
            position_id=pos.position_id,
            asset=pos.asset,
            client_order_id_prefix=f"{pos.position_id}-sr",
            dust_shares=dust_shares,
            fallback_floor=round(max(0.01, start_price - 0.15), 2),
        )

        if filled_shares > 0:
            fill_price = fill_price_avg
            entry_cost = entry * (1.0 + taker_fee(entry, category="crypto price"))
            exit_proceeds = fill_price * (1.0 - taker_fee(fill_price, category="crypto price"))
            pnl = round((exit_proceeds - entry_cost) * filled_shares, 4)
            # Only close fully when residual ≤ dust; otherwise hard exit handles
            # the remaining shares as the backstop.
            pos.hard_exit_filled_shares = filled_shares
            pos.hard_exit_fill_price = fill_price
            pos.actual_pnl_usd = pnl
            if remaining_shares <= dust_shares + 1e-6:
                pos.phase = BracketPhase.HARD_EXITED
                pos.hard_exit_reason = "SHALLOW_REVERSAL_SELL"
                pos.p1_shares = 0.0        # prevent on_window_close from double-counting
                pos.closed_at = time.time()
            else:
                # Partial fill — reduce tracked shares, hand remainder to hard exit.
                # Set hard_exit_reason so this layer does not fire again on the next
                # tick and overwrite the already-realized accounting fields.
                # Hard exit seeds its own accumulators from pos.actual_pnl_usd and
                # pos.hard_exit_filled_shares (line ~1593), so the handoff is clean.
                pos.p1_shares = remaining_shares
                pos.early_exit_partial_reason = "SHALLOW_REVERSAL_PARTIAL"
                logger.info(
                    "BracketExecutor: shallow reversal partial fill — hard exit handles "
                    "remaining  asset={}  filled={:.3f}  remaining={:.3f}  position_id={}",
                    pos.asset, filled_shares, remaining_shares, pos.position_id,
                )
            self._audit({
                "type": "SHALLOW_REVERSAL_SELL",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "entry_price": entry,
                "peak_momentum_price": round(pos.peak_momentum_price, 4),
                "momentum_price_at_sell": round(momentum_ask, 4),
                "drop_from_peak": round(pos.peak_momentum_price - momentum_ask, 4),
                "fill_price": fill_price,
                "shares": filled_shares,
                "actual_pnl_usd": pnl,
                "execution_mode": self.execution_mode,
            })
            logger.info(
                "BracketExecutor: ✅ Shallow reversal sell filled  asset={}  "
                "fill={:.4f}  entry={:.4f}  pnl={:.4f}  position_id={}",
                pos.asset, fill_price, entry, pnl, pos.position_id,
            )
        else:
            logger.warning(
                "BracketExecutor: shallow reversal sell ALL ATTEMPTS FAILED — "
                "hard exit remains as backstop  asset={}  position_id={}",
                pos.asset, pos.position_id,
            )

    # ── Layer 3: Pre-arm crossback stop ──────────────────────────────────

    async def _check_crossback_stop(
        self,
        pos: BracketPosition,
        yes_ask: float,
        no_ask: float,
        *,
        yes_bid: float = 0.0,
        no_bid: float = 0.0,
    ) -> None:
        """
        Sell the Phase-1 leg when the price never moved in our favour (Phase 2
        was never armed) and the momentum price has fallen crossback_stop_buffer
        below the entry price.

        Data shows 9/9 "never-armed" positions hard-exited (0% settle rate).
        Exiting early at entry-minus-buffer saves ~$0.30–0.55 versus waiting for
        the 0.50 hard exit, since all prices pass through this level on the way
        down anyway.

        This runs before _check_hard_exit so it fires at a better price.
        The hard exit remains as the backstop if this sell fails.
        """
        # Also active when an immediately-placed resting P2 order is live:
        # if P1 reverses before P2 fills, cancel the resting order and exit P1.
        _immediate_p2_pending = (
            pos.phase == BracketPhase.PHASE2_PENDING
            and pos.p2_immediate_placement
            and bool(pos.p2_resting_order_id)
        )
        if pos.phase != BracketPhase.PHASE1_FILLED and not _immediate_p2_pending:
            return
        if pos.hard_exit_reason or pos.early_exit_partial_reason:
            return
        # Only fires when Phase 2 was NEVER armed (safe_opposite_price = 0).
        # Immediate placement leaves safe_opposite_price = 0, so crossback
        # continues to protect P1 even while the resting order is live.
        if pos.safe_opposite_price > 0:
            return

        buffer = float(
            getattr(self._cfg, "crossback_stop_buffer", 0.05) or 0.05
        )
        entry = pos.p1_fill_price or pos.p1_price
        momentum_ask = yes_ask if pos.momentum_side == "YES" else no_ask
        if momentum_ask <= 0:
            return
        if momentum_ask > entry - buffer:
            return  # not dropped enough yet

        # Respect the same min-hold grace window as _check_hard_exit so that
        # stale post-fill bid prices can't fire the crossback within 1 second
        # of fill.  During the grace window we only allow selling if the price
        # has collapsed below the catastrophic floor.
        # Crossback has its own SHORT grace — just enough to skip stale post-fill
        # orderbook noise (~3s).  It intentionally does NOT inherit
        # hard_exit_min_hold_seconds (which can be 45s to protect ordinary stops).
        # A collapsing price must trigger crossback within seconds, not minutes.
        seconds_since_fill = time.time() - (pos.p1_filled_at or pos.opened_at)
        crossback_hold = float(getattr(self._cfg, "crossback_min_hold_seconds", 1.0) or 1.0)
        effective_min_hold = max(0.5, crossback_hold)  # absolute floor: 0.5s (race condition safety only)
        catastrophic_floor = float(getattr(self._cfg, "hard_exit_min_hold_catastrophic_stop", 0.0) or 0.0)
        if seconds_since_fill < effective_min_hold:
            # Inside tiny grace — only fire if price is catastrophically bad
            if catastrophic_floor <= 0 or momentum_ask > catastrophic_floor:
                return  # price not catastrophic yet — wait for grace window to expire

        # If an immediately-placed resting P2 order is live, cancel it before
        # selling P1.  _cancel_resting_p2_and_reconcile sets pos.phase to either
        # BRACKET_COMPLETE (race-fill) or PHASE1_FILLED (clean/partial cancel).
        if pos.p2_resting_order_id:
            await self._cancel_resting_p2_and_reconcile(pos, "crossback_stop")
            if pos.phase == BracketPhase.BRACKET_COMPLETE:
                return  # race: P2 filled just before cancel — bracket locked, skip exit

        sellable_bid = yes_bid if pos.momentum_side == "YES" else no_bid
        start_price = round(sellable_bid if sellable_bid > 0 else max(0.01, momentum_ask - 0.02), 2)
        # Extended ladder — old 3-price [start, -1c, -2c] stopped at 0.40 while
        logger.info(
            "BracketExecutor: ▶ Crossback stop (never armed)  asset={}  entry={:.4f}  "
            "now={:.4f}  buffer={:.4f}  start_price={:.4f}  position_id={}",
            pos.asset, entry, momentum_ask, buffer, start_price, pos.position_id,
        )

        # Lightweight sell-readiness: refresh token allowance before attempting.
        ensure_allowance = getattr(self._client, "ensure_token_sell_allowance", None)
        if callable(ensure_allowance):
            try:
                await ensure_allowance(pos.p1_token_id)
            except Exception as exc:
                logger.warning(
                    "BracketExecutor: crossback stop allowance refresh failed — "
                    "proceeding anyway  asset={}  token={}  error={}  position_id={}",
                    pos.asset, pos.p1_token_id, exc, pos.position_id,
                )

        dust_shares = float(getattr(self._cfg, "hard_exit_dust_shares", 0.5))

        # Sweep the live bid stack — one order book fetch, FAK at each bid level,
        # accumulating fills across levels.  Strictly better than a fixed FOK
        # ladder: we never waste a round-trip at a price with no bids, and partial
        # liquidity at each level is captured rather than skipped.
        filled_shares, fill_price_avg, remaining_shares = await self._sweep_book_sell(
            token_id=pos.p1_token_id,
            shares=pos.p1_shares,
            position_id=pos.position_id,
            asset=pos.asset,
            client_order_id_prefix=f"{pos.position_id}-cb",
            dust_shares=dust_shares,
            fallback_floor=round(max(0.01, start_price - 0.15), 2),
        )

        if filled_shares > 0:
            fill_price = fill_price_avg
            entry_cost = entry * (1.0 + taker_fee(entry, category="crypto price"))
            exit_proceeds = fill_price * (1.0 - taker_fee(fill_price, category="crypto price"))
            pnl = round((exit_proceeds - entry_cost) * filled_shares, 4)
            # Only close fully when residual ≤ dust; otherwise hard exit handles
            # the remaining shares as the backstop.
            pos.hard_exit_filled_shares = filled_shares
            pos.hard_exit_fill_price = fill_price
            pos.actual_pnl_usd = pnl
            if remaining_shares <= dust_shares + 1e-6:
                pos.phase = BracketPhase.HARD_EXITED
                pos.hard_exit_reason = "CROSSBACK_STOP"
                pos.p1_shares = 0.0        # prevent on_window_close from double-counting
                pos.closed_at = time.time()
            else:
                # Partial fill — reduce tracked shares, hand remainder to hard exit.
                # Set hard_exit_reason so this layer does not fire again on the next
                # tick and overwrite the already-realized accounting fields.
                # Hard exit seeds its own accumulators from pos.actual_pnl_usd and
                # pos.hard_exit_filled_shares (line ~1593), so the handoff is clean.
                pos.p1_shares = remaining_shares
                pos.early_exit_partial_reason = "CROSSBACK_PARTIAL"
                logger.info(
                    "BracketExecutor: crossback stop partial fill — hard exit handles "
                    "remaining  asset={}  filled={:.3f}  remaining={:.3f}  position_id={}",
                    pos.asset, filled_shares, remaining_shares, pos.position_id,
                )
            self._audit({
                "type": "CROSSBACK_STOP",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "entry_price": entry,
                "momentum_price_at_exit": round(momentum_ask, 4),
                "buffer_used": buffer,
                "fill_price": fill_price,
                "shares": filled_shares,
                "actual_pnl_usd": pnl,
                "execution_mode": self.execution_mode,
            })
            logger.info(
                "BracketExecutor: ✅ Crossback stop filled  asset={}  "
                "fill={:.4f}  entry={:.4f}  pnl={:.4f}  position_id={}",
                pos.asset, fill_price, entry, pnl, pos.position_id,
            )
        else:
            logger.warning(
                "BracketExecutor: crossback stop ALL ATTEMPTS FAILED — "
                "hard exit remains as backstop  asset={}  position_id={}",
                pos.asset, pos.position_id,
            )

    # ── Phase 2 — trigger evaluation ─────────────────────────────────────

    async def _check_phase2(
        self, pos: BracketPosition, yes_ask: float, no_ask: float
    ) -> None:
        """
        Evaluate Phase 2 entry conditions every poll cycle.

        Trigger logic:
          1. Track the running minimum of the opposite-side ask.
          2. Save y_safe the FIRST time the opposite side reaches the configured
             safe zone and the bracket is profitable after fees.
          3. If the market reaches target_y_price, tighten y_safe downward
             (TIGHTEN step; optional — BREACH can fire before TIGHTEN occurs).
          4. Require the move to continue below the current y_safe by at least
             phase2_reversal_threshold (BREACH of current safe_price).
          5a. Resting limit mode (phase2_resting_limit_enabled=True):
              Post a GTC buy at the current safe_price immediately on BREACH.
              The exchange fills passively when price recovers; no reactive
              tick-timing required.  If TIGHTEN fired first, safe_price is the
              tightened level; otherwise it is the original arm level.
          5b. Reactive FOK mode (default):
              Wait for the opposite side to reclaim y_safe on reversal, then
              fire a FOLLOW_TAKER order.
          6. The bracket must still be profitable at the observed entry price.
          7. Phase 2 retry cooldown must have elapsed (FOK path only).
        """
        y_price = no_ask if pos.momentum_side == "YES" else yes_ask
        if y_price <= 0:
            return

        # Always track the true floor, even while waiting or cooling down.
        if y_price < pos.min_opposite_price:
            pos.min_opposite_price = y_price

        x_cost = pos.p1_fill_price or pos.p1_price
        fee_x = taker_fee(x_cost, category="crypto price")
        fee_y = taker_fee(y_price, category="crypto price")
        net_margin = 1.0 - x_cost * (1.0 + fee_x) - y_price * (1.0 + fee_y)
        min_locked_profit = max(
            float(getattr(self._cfg, "phase2_min_locked_profit_per_share", 0.0) or 0.0),
            0.0,
        )
        profitable_y_ceiling = max_profitable_opposite_price(
            x_cost,
            min_net_margin=min_locked_profit,
            category="crypto price",
        )

        # Arm from the dynamic profitable ceiling implied by the actual Phase 1
        # fill. If the move later reaches the preferred target zone, tighten the
        # reclaim anchor downward to that better observed level.
        if pos.safe_opposite_price <= 0:
            if (
                profitable_y_ceiling > 0
                and y_price <= profitable_y_ceiling
                and net_margin >= min_locked_profit
            ):
                arm_price = y_price if y_price <= self._cfg.target_y_price else profitable_y_ceiling
                pos.safe_opposite_price = round(arm_price, 6)
                logger.info(
                    "BracketExecutor: Phase 2 armed  asset={}  safe_y={:.4f}  "
                    "profit_ceiling={:.4f}  x_cost={:.4f}  net_margin={:.4f}  position_id={}",
                    pos.asset, pos.safe_opposite_price, profitable_y_ceiling, x_cost, net_margin, pos.position_id,
                )
                self._audit({
                    "type": "PHASE2_SAFE_ARMED",
                    "position_id": pos.position_id,
                    "asset": pos.asset,
                    "safe_opposite_price": pos.safe_opposite_price,
                    "profit_ceiling": round(profitable_y_ceiling, 6),
                    "net_margin": round(net_margin, 6),
                })
            return

        reversal = self._cfg.phase2_reversal_threshold
        safe_price = pos.safe_opposite_price

        # Compute the y2 "ideal anchor" — the price at which the bracket would
        # lock in phase2_target_profit_per_share net profit per share.  This is
        # computed dynamically from the actual Phase 1 fill price so it adapts
        # to every entry rather than using a hardcoded target.
        # OG design: y1 = safe_y (thin profit), y2 = ideal_y (fat profit).
        # Do NOT buy Phase 2 while momentum is still going our way — only buy
        # when price reverses BACK to whichever level it last visited.
        target_profit = float(
            getattr(self._cfg, "phase2_target_profit_per_share", 0.0) or 0.0
        )
        if target_profit > 0:
            ideal_y = max_profitable_opposite_price(
                x_cost,
                min_net_margin=target_profit,
                category="crypto price",
            )
        else:
            # Legacy fallback: use the fixed target_y_price from config
            ideal_y = float(self._cfg.target_y_price)

        # Tighten the Phase 2 anchor from y1 (safe_y) down to y2 (ideal_y) if
        # momentum has carried the opposite price all the way to the ideal level.
        # This means the next reversal buys at y2, locking in fat profit instead
        # of the thin profit available at y1.
        if (
            not pos.phase2_tightened
            and ideal_y > 0
            and ideal_y < safe_price
            and y_price <= ideal_y
        ):
            y1_price = safe_price  # capture y1 before overwriting
            pos.safe_opposite_price = round(y_price, 6)
            safe_price = pos.safe_opposite_price
            pos.phase2_tightened = True
            # The price was already below the old safe_y (y1) to get here,
            # so the breach is already confirmed against the old anchor.
            # Preserve dipped_below_safe_price = True so the reclaim at the
            # new anchor (y2) can fire immediately on the bounce — without this
            # the breach check against the new safe_price would reset the flag
            # and the bot would miss the y2 buy entirely.
            pos.dipped_below_safe_price = True
            logger.info(
                "BracketExecutor: Phase 2 tightened to ideal y2  asset={}  "
                "y1={:.4f}  y2={:.4f}  ideal_y_target={:.4f}  "
                "profit_ceiling={:.4f}  x_cost={:.4f}  net_margin={:.4f}  position_id={}",
                pos.asset, y1_price, safe_price, ideal_y,
                profitable_y_ceiling, x_cost, net_margin, pos.position_id,
            )
            self._audit({
                "type": "PHASE2_SAFE_TIGHTENED",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "y1_safe_price": round(y1_price, 6),
                "y2_ideal_price": round(safe_price, 6),
                "safe_opposite_price": safe_price,
                "ideal_y_target": round(ideal_y, 6),
                "profit_ceiling": round(profitable_y_ceiling, 6),
                "net_margin": round(net_margin, 6),
            })

        # Require continuation below the remembered safe level before we count
        # a reclaim as meaningful.
        breached_safe = pos.min_opposite_price <= safe_price - reversal
        if breached_safe and not pos.dipped_below_safe_price:
            logger.info(
                "BracketExecutor: Phase 2 continuation confirmed  asset={}  "
                "safe_y={:.4f}  floor_now={:.4f}  position_id={}",
                pos.asset, safe_price, pos.min_opposite_price, pos.position_id,
            )
            pos.p2_breach_ts = time.time()   # stamp breach time for latency tracking
            self._audit({
                "type": "PHASE2_SAFE_BREACHED",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "safe_opposite_price": safe_price,
                "y_price": round(pos.min_opposite_price, 6),
            })
            # Resting limit path: post a GTC buy at safe_y immediately on first
            # breach.  The exchange fills it passively when price recovers —
            # no reactive tick-timing required.
            if bool(getattr(self._cfg, "phase2_resting_limit_enabled", False)):
                pos.dipped_below_safe_price = True  # set before async call
                await self._post_phase2_resting_order(pos, safe_price)
                return
        # Preserve breach confirmation across the tighten event.  When tighten
        # fires (y2 reached), dipped_below_safe_price is forced True above
        # because the price was already below the old y1 anchor.  The
        # breached_safe recomputation against the new y2 anchor would otherwise
        # reset the flag to False (price is AT y2, not yet below it) and the
        # bot would never buy on the y2 reclaim.
        if not (pos.phase2_tightened and pos.dipped_below_safe_price):
            pos.dipped_below_safe_price = bool(breached_safe)
        if y_price <= safe_price - reversal:
            return

        if not pos.dipped_below_safe_price:
            return

        # Cooldown gate (after tracking safe-level state)
        if time.time() - pos.p2_last_attempt_ts < self._P2_RETRY_COOLDOWN:
            return

        # Reclaim must come back to the remembered safe level without chasing
        # materially above it.
        if y_price < safe_price or y_price > safe_price + reversal:
            return
        if net_margin < min_locked_profit:
            return

        logger.info(
            "BracketExecutor: ▶ Phase 2 reclaim trigger!  "
            "asset={}  safe_y={:.4f}  y_floor={:.4f}  y_now={:.4f}  "
            "x_cost={:.4f}  net_margin={:.4f}  position_id={}",
            pos.asset, safe_price, pos.min_opposite_price, y_price,
            x_cost, net_margin, pos.position_id,
        )
        await self._place_phase2(pos, y_price, profitable_y_ceiling)

    async def _place_phase2(
        self, pos: BracketPosition, y_price: float, fok_ceiling: float
    ) -> None:
        """
        Place the Phase 2 (opposite_side) buy order.

        FIX #4 + #5: use FOLLOW_TAKER for Phase 2.
          - When the trigger fires we need to lock the bracket NOW before the
            opposite side bounces back.  A PASSIVE_LIMIT resting bid at the
            reversal price risks missing the fill window entirely.
          - FOLLOW_TAKER fills at current market price or fails immediately.
          - On success we mark BRACKET_COMPLETE immediately (no polling needed).

        FIX #6: one immediate FOK retry on rejection.
          - If the book moved between reclaim detection and order submission,
            retry once at y_price + phase2_fok_retry_slippage, capped at
            fok_ceiling (the profitable_y_ceiling from the caller).
        """
        pos.phase = BracketPhase.PHASE2_PENDING   # prevent re-entry next tick
        p2_fok_submit_ts = time.time()
        pos.p2_last_attempt_ts = p2_fok_submit_ts
        breach_to_submit_ms = round((p2_fok_submit_ts - pos.p2_breach_ts) * 1000, 1) if pos.p2_breach_ts > 0 else None

        entry_style = self._cfg.phase2_entry_style
        shares = pos.p1_shares   # symmetric sizing matches both legs

        # Build attempt price list: base price (with latency buffer), then one
        # retry at the FOK ceiling.
        #
        # phase2_fok_entry_buffer: lift the FIRST attempt above the detection
        # price.  By the time the FOK reaches the exchange the ask has already
        # moved slightly; submitting at the raw reclaim price almost always
        # results in an immediate kill.  Capped at fok_ceiling so the bracket
        # margin is never blown.
        fok_entry_buffer = float(
            getattr(self._cfg, "phase2_fok_entry_buffer", 0.01) or 0.0
        )
        base_price = round(
            min(max(y_price + fok_entry_buffer, 0.01), fok_ceiling, 0.99), 4
        )
        attempt_prices: list[float] = [base_price]
        fok_slippage = float(getattr(self._cfg, "phase2_fok_retry_slippage", 0.02) or 0.0)
        if entry_style == "FOLLOW_TAKER" and fok_slippage > 0:
            retry_price = round(min(y_price + fok_slippage, fok_ceiling, 0.99), 4)
            if retry_price >= base_price + 0.005:  # meaningful headroom (≥ half a cent)
                attempt_prices.append(retry_price)

        for attempt_idx, entry_price in enumerate(attempt_prices):
            is_retry = attempt_idx > 0

            logger.info(
                "BracketExecutor: placing Phase 2{}  asset={}  style={}  "
                "token={}  price={:.4f}  shares={:.1f}",
                " (FOK retry)" if is_retry else "",
                pos.asset, entry_style, pos.p2_token_id, entry_price, shares,
            )

            try:
                result = await self._client.place_buy_order(
                    token_id=pos.p2_token_id,
                    price=entry_price,
                    size=shares,
                    entry_style=entry_style,
                    client_order_id=f"{pos.position_id}-p2{'r' if is_retry else ''}",
                )
            except Exception as exc:
                exc_str = str(exc).lower()
                # Use apostrophe-agnostic substrings: the Polymarket API error
                # "order couldn't be fully filled" may contain a Unicode
                # right-single-quote (U+2019) rather than an ASCII apostrophe,
                # which would cause an exact string match to silently fail and
                # skip the retry entirely.
                is_fok_rejection = (
                    ("fully filled" in exc_str and "fok" in exc_str)
                    or "fok orders" in exc_str
                    or ("fully filled" in exc_str and "status_code=400" in exc_str)
                )
                if not is_retry and is_fok_rejection and len(attempt_prices) > 1:
                    logger.info(
                        "BracketExecutor: Phase 2 FOK rejected at {:.4f} — "
                        "retrying at {:.4f}",
                        entry_price, attempt_prices[1],
                    )
                    continue
                # Non-FOK error, or last attempt — revert for 15s cooldown retry.
                pos.phase = BracketPhase.PHASE1_FILLED
                logger.error("BracketExecutor: Phase 2 FAILED — {} (retry in {}s)",
                             exc, self._P2_RETRY_COOLDOWN)
                self._audit({
                    "type": "PHASE2_ORDER_FAILED",
                    "position_id": pos.position_id,
                    "asset": pos.asset,
                    "attempted_price": entry_price,
                    "breach_to_submit_ms": breach_to_submit_ms,
                    "error": str(exc),
                })
                return

            pos.p2_order_id = result.get("exchange_order_id", "")
            pos.p2_price = entry_price
            pos.p2_shares = shares
            pos.p2_notional_usd = round(entry_price * shares, 4)

            # FOLLOW_TAKER must be explicitly confirmed as filled.
            if entry_style == "FOLLOW_TAKER":
                filled, fill_price, fill_payload = await self._confirm_follow_taker_fill(
                    order_result=result,
                    order_id=pos.p2_order_id,
                    expected_size=shares,
                    fallback_price=entry_price,
                )
                if not filled:
                    if not is_retry and len(attempt_prices) > 1:
                        logger.info(
                            "BracketExecutor: Phase 2 FOK not filled at {:.4f} — "
                            "retrying at {:.4f}",
                            entry_price, attempt_prices[1],
                        )
                        continue
                    pos.phase = BracketPhase.PHASE1_FILLED
                    logger.warning(
                        "BracketExecutor: Phase 2 not filled after submission  "
                        "asset={} status={} position_id={}",
                        pos.asset,
                        self._normalized_status(fill_payload),
                        pos.position_id,
                    )
                    self._audit({
                        "type": "PHASE2_NOT_FILLED",
                        "position_id": pos.position_id,
                        "asset": pos.asset,
                        "order_id": pos.p2_order_id,
                        "status": self._normalized_status(fill_payload),
                        "fill_payload": fill_payload,
                    })
                    return
                pos.p2_fill_price = fill_price
                pos.p2_actual_filled_shares = pos.p2_shares   # FOK fills fully or not at all
                pos.phase = BracketPhase.BRACKET_COMPLETE
            else:
                # PASSIVE_LIMIT: order placed, will be confirmed later via poll
                # Phase stays PHASE2_PENDING until we verify
                # (Phase 2 PASSIVE_LIMIT poll is handled in _poll_phase2_fill)
                pos.p2_fill_price = 0.0

            # Order placed (and filled if FOLLOW_TAKER) — exit the retry loop.
            break

        x_cost = pos.p1_fill_price or pos.p1_price
        guaranteed = round(
            1.0
            - x_cost * (1.0 + taker_fee(x_cost, category="crypto price"))
            - pos.p2_price * (1.0 + taker_fee(pos.p2_price, category="crypto price")),
            6,
        )

        logger.info(
            "BracketExecutor: Phase 2 PLACED — bracket LOCKED 🔒  "
            "asset={}  p1={:.4f}  p2={:.4f}  "
            "guaranteed_margin={:.4f}  order_id={}",
            pos.asset, x_cost, pos.p2_price, guaranteed, pos.p2_order_id,
        )
        self._audit({
            "type": "PHASE2_ORDER_PLACED",
            "position_id": pos.position_id,
            "asset": pos.asset,
            "entry_style": entry_style,
            "p2_token_id": pos.p2_token_id,
            "p2_price": pos.p2_price,
            "p2_fill_price": pos.p2_fill_price,
            "p2_shares": shares,
            "p2_order_id": pos.p2_order_id,
            "p1_fill_price": pos.p1_fill_price or pos.p1_price,
            "guaranteed_margin": guaranteed,
            "breach_to_submit_ms": breach_to_submit_ms,
            "execution_mode": self.execution_mode,
        })

    # ── Phase 2 resting limit — post + poll ──────────────────────────────

    async def _post_phase2_resting_order(
        self, pos: BracketPosition, safe_price: float
    ) -> None:
        """
        Post a GTC resting buy at safe_price for the Phase 2 leg.

        Called once on first BREACH when phase2_resting_limit_enabled is True.
        The order sits passively on the book; _poll_phase2_resting_order checks
        its status each tick.  Cancelled on hard exit or window close.
        """
        pos.phase = BracketPhase.PHASE2_PENDING   # prevent re-entry
        shares = pos.p1_shares

        logger.info(
            "BracketExecutor: ▶ Phase 2 resting limit  asset={}  "
            "token={}  price={:.4f}  shares={:.1f}  position_id={}",
            pos.asset, pos.p2_token_id, safe_price, shares, pos.position_id,
        )
        try:
            result = await self._client.place_buy_order(
                token_id=pos.p2_token_id,
                price=safe_price,
                size=shares,
                entry_style="GTC",
                client_order_id=f"{pos.position_id}-p2-resting",
            )
        except Exception as exc:
            pos.phase = BracketPhase.PHASE1_FILLED
            logger.error(
                "BracketExecutor: Phase 2 resting order FAILED  asset={}  "
                "price={:.4f}  error={}  position_id={}",
                pos.asset, safe_price, exc, pos.position_id,
            )
            self._audit({
                "type": "PHASE2_RESTING_ORDER_FAILED",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "attempted_price": safe_price,
                "error": str(exc),
                "execution_mode": self.execution_mode,
            })
            return

        order_id = str(result.get("exchange_order_id") or "")
        pos.p2_order_id = order_id          # used by on_window_close cancel
        pos.p2_resting_order_id = order_id  # discriminator for resting path
        pos.p2_resting_posted = True        # diagnostic: resting order was successfully placed
        pos.p2_price = safe_price
        pos.p2_shares = shares
        pos.p2_notional_usd = round(safe_price * shares, 4)
        pos.p2_last_attempt_ts = time.time()

        x_cost = pos.p1_fill_price or pos.p1_price
        guaranteed = round(
            1.0
            - x_cost * (1.0 + taker_fee(x_cost, category="crypto price"))
            - safe_price * (1.0 + taker_fee(safe_price, category="crypto price")),
            6,
        )
        logger.info(
            "BracketExecutor: Phase 2 resting order posted  asset={}  "
            "order_id={}  price={:.4f}  guaranteed_margin={:.4f}  position_id={}",
            pos.asset, order_id, safe_price, guaranteed, pos.position_id,
        )
        self._audit({
            "type": "PHASE2_RESTING_ORDER_POSTED",
            "position_id": pos.position_id,
            "asset": pos.asset,
            "p2_token_id": pos.p2_token_id,
            "p2_price": safe_price,
            "p2_shares": shares,
            "p2_order_id": order_id,
            "p1_fill_price": x_cost,
            "guaranteed_margin": guaranteed,
            "execution_mode": self.execution_mode,
        })

    async def _poll_phase2_resting_order(self, pos: BracketPosition) -> None:
        """
        Poll the status of the resting Phase 2 GTC order each tick.

        - FILLED / MATCHED  → record fill, transition to BRACKET_COMPLETE
        - CANCELLED / EXPIRED / FAILED → clear order, back to PHASE1_FILLED
        - Still open        → no-op, poll again next tick
        """
        order_id = pos.p2_resting_order_id
        if not order_id:
            pos.phase = BracketPhase.PHASE1_FILLED
            return

        try:
            payload = await self._client.get_order_status(order_id)
        except Exception as exc:
            logger.warning(
                "BracketExecutor: P2 resting poll failed  asset={}  "
                "order_id={}  error={}  position_id={}",
                pos.asset, order_id, exc, pos.position_id,
            )
            return   # keep polling next tick

        status = self._normalized_status(payload)
        filled_size = float(payload.get("filled_size") or 0.0)
        avg_price = float(payload.get("average_fill_price") or 0.0) or pos.p2_price

        # Tolerance of 0.5 shares handles API rounding noise (e.g. 4.9999 vs 5.0)
        # and genuine near-full fills — fractional remainder is silently ignored.
        fully_filled = (
            status in {"FILLED", "MATCHED"}
            or (filled_size > 0 and filled_size >= pos.p2_shares - 0.5)
        )

        if fully_filled:
            # If the order isn't cleanly FILLED/MATCHED the near-full tolerance
            # path fired: a small residual (< 0.5 shares) may still be resting on
            # the book.  Cancel it now so it can't fill unexpectedly and create an
            # untracked position — especially important when max_entries_per_window>1
            # allows a second Phase-1 entry in the same window.
            if status not in {"FILLED", "MATCHED"}:
                try:
                    await self._client.cancel_order(order_id)
                    logger.info(
                        "BracketExecutor: cancelled residual P2 resting order "
                        "(near-full tolerance)  asset={}  order_id={}  "
                        "filled={:.4f}/{:.4f}  position_id={}",
                        pos.asset, order_id, filled_size, pos.p2_shares, pos.position_id,
                    )
                except Exception as exc:
                    logger.warning(
                        "BracketExecutor: could not cancel residual P2 resting order — "
                        "orphan may remain  asset={}  order_id={}  error={}  position_id={}",
                        pos.asset, order_id, exc, pos.position_id,
                    )
            pos.p2_fill_price = avg_price
            pos.p2_actual_filled_shares = filled_size if filled_size > 0 else pos.p2_shares
            pos.p2_resting_order_id = ""
            pos.phase = BracketPhase.BRACKET_COMPLETE
            x_cost = pos.p1_fill_price or pos.p1_price
            guaranteed = round(
                1.0
                - x_cost * (1.0 + taker_fee(x_cost, category="crypto price"))
                - avg_price * (1.0 + taker_fee(avg_price, category="crypto price")),
                6,
            )
            # NOTE: actual_pnl_usd is intentionally NOT written here.
            # on_window_close() is the sole PnL authority at settlement — keeping
            # this consistent with the FOK path prevents double-counting.
            logger.info(
                "BracketExecutor: ✅ Phase 2 resting filled — bracket LOCKED 🔒  "
                "asset={}  fill={:.4f}  guaranteed={:.4f}  position_id={}",
                pos.asset, avg_price, guaranteed, pos.position_id,
            )
            self._audit({
                "type": "PHASE2_RESTING_FILLED",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "p2_order_id": order_id,
                "p2_fill_price": avg_price,
                "p2_shares": pos.p2_shares,
                "p1_fill_price": x_cost,
                "guaranteed_margin": guaranteed,
                "execution_mode": self.execution_mode,
            })

        elif status in {"CANCELLED", "EXPIRED", "FAILED", "REJECTED"}:
            if filled_size > 0:
                # Partial fill before cancellation: record the mini-bracket hedge.
                # Hard exit will sell only the unhedged remainder; settlement will
                # split PnL between the bracketed and directional portions.
                pos.p2_partial_filled_shares = round(filled_size, 6)
                pos.p2_partial_fill_price    = avg_price
                logger.warning(
                    "BracketExecutor: resting P2 partially filled then {}  "
                    "asset={}  filled={:.3f}/{:.3f}  price={:.4f}  position_id={}",
                    status, pos.asset, filled_size, pos.p2_shares, avg_price, pos.position_id,
                )
            else:
                logger.warning(
                    "BracketExecutor: Phase 2 resting order dead  asset={}  "
                    "order_id={}  status={}  position_id={}",
                    pos.asset, order_id, status, pos.position_id,
                )
            pos.p2_resting_order_id = ""
            pos.p2_order_id         = ""
            pos.phase               = BracketPhase.PHASE1_FILLED
            self._audit({
                "type":          "PHASE2_RESTING_CANCELLED",
                "position_id":   pos.position_id,
                "asset":         pos.asset,
                "order_id":      order_id,
                "status":        status,
                "filled_size":   round(filled_size, 6),
                "partial_hedge": filled_size > 0,
            })
        # else: status is OPEN / LIVE / UNKNOWN — keep polling next tick

    # ================================================================== #
    # Window close — cancellation + settlement
    # ================================================================== #

    async def on_window_close(
        self, window_ts: int, asset: str, yes_won: bool | None
    ) -> None:
        """
        Called when a 15-minute window rolls over to the next.

        Actions per position state:
          PHASE1_PENDING   → CANCEL the open order (prevents stale CLOB orders)
          PHASE2_PENDING   → CANCEL the open Phase 2 order; settle as Phase1-only
          PHASE1_FILLED    → settle as Phase 1-only; P&L depends on direction
          BRACKET_COMPLETE → settle bracket; P&L guaranteed regardless of direction

        Binary markets resolve automatically — we don't need to place sell orders.
        Tokens that resolve $1 are claimed by the CLOB automatically.
        """
        for pos in list(self._positions.values()):
            if pos.window_ts != window_ts or pos.asset != asset:
                continue
            if pos.phase in (
                BracketPhase.PHASE1_ONLY_CLOSED,
                BracketPhase.HARD_EXITED,
                BracketPhase.CANCELLED,
            ):
                self._store_window_summary(pos)
                continue

            pos.closed_at = time.time()
            pos.outcome = (
                "YES_WINS" if yes_won is True
                else "NO_WINS" if yes_won is False
                else "UNKNOWN"
            )

            # ── Cancel unfilled Phase 1 ───────────────────────────────────
            if pos.phase == BracketPhase.PHASE1_PENDING:
                await self._cancel_order(pos.p1_order_id, pos, "window_close_p1")
                pos.phase = BracketPhase.CANCELLED
                self._audit({
                    "type": "PHASE1_CANCELLED_WINDOW_CLOSE",
                    "position_id": pos.position_id,
                    "asset": pos.asset,
                    "window_ts": window_ts,
                })
                self._store_window_summary(pos)
                continue

            # FIX #6: Cancel pending Phase 2 order before settling; reconcile any
            # partial fill that raced the cancel.  After this call, phase is either
            # BRACKET_COMPLETE (race-fill) or PHASE1_FILLED (partial/clean cancel).
            # Both fall through to the appropriate settlement block below.
            if pos.phase == BracketPhase.PHASE2_PENDING:
                await self._cancel_resting_p2_and_reconcile(pos, "window_close")

            # ── Settle BRACKET_COMPLETE ───────────────────────────────────
            if pos.phase == BracketPhase.BRACKET_COMPLETE:
                x = pos.p1_fill_price or pos.p1_price
                y = pos.p2_fill_price or pos.p2_price
                cost = (
                    x * (1.0 + taker_fee(x, category="crypto price"))
                    + y * (1.0 + taker_fee(y, category="crypto price"))
                )
                # Use the smaller of the two leg sizes — near-full Phase 2 fills
                # (e.g. 4.7 of 5.0 shares) leave a tiny unhedged remainder that
                # we intentionally ignore rather than try to trade out.
                settled_shares = min(
                    pos.p1_shares,
                    pos.p2_actual_filled_shares if pos.p2_actual_filled_shares > 0 else pos.p1_shares,
                )
                # One token pays $1/share, other pays $0/share → net = $1/share
                pos.actual_pnl_usd = round(pos.actual_pnl_usd + (1.0 - cost) * settled_shares, 4)
                # Terminal state — frees concurrency slot for next window
                pos.phase = BracketPhase.BRACKET_SETTLED
                logger.info(
                    "BracketExecutor: BRACKET SETTLED 🏆  asset={}  outcome={}  "
                    "pnl=${:.4f}  position_id={}",
                    asset, pos.outcome, pos.actual_pnl_usd, pos.position_id,
                )

            # ── Settle Phase 1 only ───────────────────────────────────────
            else:
                pos.phase = BracketPhase.PHASE1_ONLY_CLOSED
                x    = pos.p1_fill_price or pos.p1_price
                cost = x * (1.0 + taker_fee(x, category="crypto price"))

                if pos.outcome == "UNKNOWN":
                    pnl_per_share = 0.0
                elif (
                    (pos.momentum_side == "YES" and pos.outcome == "YES_WINS")
                    or (pos.momentum_side == "NO"  and pos.outcome == "NO_WINS")
                ):
                    pnl_per_share = 1.0 - cost   # won: received $1, paid cost
                else:
                    pnl_per_share = -cost          # lost: received $0, paid cost

                # If a resting P2 order partially filled before being cancelled,
                # split the remaining position into bracketed and directional
                # components.  After a hard exit on unhedged shares, pos.p1_shares
                # already reflects only what remains, so directional = p1_shares -
                # bracketed naturally converges to zero for the hedged portion.
                bracketed_shares   = float(pos.p2_partial_filled_shares or 0.0)
                directional_shares = max(0.0, float(pos.p1_shares) - bracketed_shares)
                directional_pnl    = pnl_per_share * directional_shares

                bracket_pnl = 0.0
                if bracketed_shares > 0:
                    y = pos.p2_partial_fill_price
                    guaranteed_per_share = round(
                        1.0
                        - x * (1.0 + taker_fee(x, category="crypto price"))
                        - y * (1.0 + taker_fee(y, category="crypto price")),
                        6,
                    )
                    bracket_pnl = round(guaranteed_per_share * bracketed_shares, 4)
                    logger.info(
                        "BracketExecutor: partial P2 hedge at settlement  "
                        "asset={}  bracketed={:.3f}  bracket_pnl={:.4f}  position_id={}",
                        pos.asset, bracketed_shares, bracket_pnl, pos.position_id,
                    )

                pos.actual_pnl_usd = round(
                    pos.actual_pnl_usd + directional_pnl + bracket_pnl, 4
                )
                logger.info(
                    "BracketExecutor: P1-ONLY SETTLED  asset={}  outcome={}  "
                    "momentum={}  pnl=${:.4f}  position_id={}",
                    asset, pos.outcome, pos.momentum_side,
                    pos.actual_pnl_usd, pos.position_id,
                )

            self._audit({
                "type": "POSITION_SETTLED",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "window_ts": window_ts,
                "phase_at_close": pos.phase.value,   # BRACKET_SETTLED or PHASE1_ONLY_CLOSED
                "outcome": pos.outcome,
                "actual_pnl_usd": pos.actual_pnl_usd,
                "p1_price": pos.p1_price,
                "p1_fill_price": pos.p1_fill_price,
                "p1_shares": pos.p1_initial_shares,
                "p1_remaining_shares": pos.p1_shares,
                "p2_price": pos.p2_price,
                "p2_fill_price": pos.p2_fill_price,
                "p2_partial_filled_shares": pos.p2_partial_filled_shares,
                "p2_partial_fill_price":    pos.p2_partial_fill_price,
            })
            self._store_window_summary(pos)

        # ── Tuning diagnostic: write per-window filter stats snapshot ─────
        # Written once per window close so we can track which entry-filter
        # rules are throttling signal flow over time.  Covers all windows
        # processed in this session; keys are filter reason strings + EXECUTED.
        if self._filter_stats:
            self._audit({
                "type": "WINDOW_FILTER_STATS",
                "window_ts": window_ts,
                "asset": asset,
                "lifetime_totals": dict(self._filter_stats),
                "filter_rate_pct": round(
                    100.0
                    * (sum(v for k, v in self._filter_stats.items() if k != "EXECUTED")
                       / max(1, sum(self._filter_stats.values()))),
                    1,
                ),
            })

    async def _cancel_resting_p2_and_reconcile(
        self, pos: BracketPosition, reason: str = ""
    ) -> None:
        """Cancel a live resting Phase 2 GTC order and reconcile the final fill state.

        Unlike ``_cancel_order``, this method fetches the order's final status after
        cancellation so that any partial fill that occurred before the cancel is
        recorded in ``p2_partial_filled_shares`` / ``p2_partial_fill_price``.

        Possible outcomes after this call:
        - Fully filled   → ``pos.phase = BRACKET_COMPLETE``; ``p2_fill_price`` set
        - Partially filled → ``pos.phase = PHASE1_FILLED``; ``p2_partial_*`` set
        - Clean cancel   → ``pos.phase = PHASE1_FILLED``; no partial fields changed

        Order IDs (``p2_resting_order_id``, ``p2_order_id``) are cleared in all cases.

        Args:
            pos: The position whose resting P2 order is being cancelled.
            reason: Short label written to the audit log and logger
                    (e.g. "hard_exit", "window_close").
        """
        order_id = pos.p2_resting_order_id or pos.p2_order_id
        if not order_id:
            pos.phase = BracketPhase.PHASE1_FILLED
            return

        # Step 1: send the cancel
        await self._cancel_order(order_id, pos, reason)

        # Step 2: fetch final status once to detect any partial fill that raced
        #         the cancel request.
        try:
            payload = await self._client.get_order_status(order_id)
        except Exception as exc:
            logger.warning(
                "BracketExecutor: post-cancel status fetch failed  "
                "asset={}  order_id={}  reason={}  error={}  position_id={}",
                pos.asset, order_id, reason, exc, pos.position_id,
            )
            # Cannot reconcile — fall back to clean-cancel behaviour
            pos.p2_resting_order_id = ""
            pos.p2_order_id         = ""
            pos.phase               = BracketPhase.PHASE1_FILLED
            return

        status      = self._normalized_status(payload)
        filled_size = float(payload.get("filled_size") or 0.0)
        avg_price   = float(payload.get("average_fill_price") or 0.0) or pos.p2_price

        # Tolerance of 0.5 shares handles API rounding noise and near-full fills;
        # fractional remainder is silently ignored (see p2_actual_filled_shares).
        fully_filled = (
            status in {"FILLED", "MATCHED"}
            or (filled_size > 0 and filled_size >= pos.p2_shares - 0.5)
        )

        if fully_filled:
            # Race: the order filled between our cancel decision and the exchange
            # processing it.  Treat as a successful bracket — no hard exit needed.
            pos.p2_fill_price             = avg_price
            pos.p2_actual_filled_shares   = filled_size if filled_size > 0 else pos.p2_shares
            pos.p2_resting_order_id       = ""
            pos.p2_order_id               = ""
            pos.phase                     = BracketPhase.BRACKET_COMPLETE
            x_cost = pos.p1_fill_price or pos.p1_price
            guaranteed = round(
                1.0
                - x_cost    * (1.0 + taker_fee(x_cost,    category="crypto price"))
                - avg_price * (1.0 + taker_fee(avg_price, category="crypto price")),
                6,
            )
            logger.info(
                "BracketExecutor: resting P2 fully filled on cancel reconcile 🔒  "
                "asset={}  fill={:.4f}  guaranteed={:.4f}  reason={}  position_id={}",
                pos.asset, avg_price, guaranteed, reason, pos.position_id,
            )
            self._audit({
                "type":              "PHASE2_RESTING_FILLED_ON_CANCEL",
                "position_id":       pos.position_id,
                "asset":             pos.asset,
                "order_id":          order_id,
                "p2_fill_price":     avg_price,
                "p2_shares":         pos.p2_shares,
                "guaranteed_margin": guaranteed,
                "cancel_reason":     reason,
            })

        elif filled_size > 0:
            # Partially filled before the cancel was processed — record the mini-bracket.
            pos.p2_partial_filled_shares = round(filled_size, 6)
            pos.p2_partial_fill_price    = avg_price
            pos.p2_resting_order_id      = ""
            pos.p2_order_id              = ""
            pos.phase                    = BracketPhase.PHASE1_FILLED
            logger.warning(
                "BracketExecutor: resting P2 partial fill on cancel reconcile  "
                "asset={}  filled={:.3f}/{:.3f}  price={:.4f}  reason={}  position_id={}",
                pos.asset, filled_size, pos.p2_shares, avg_price, reason, pos.position_id,
            )
            self._audit({
                "type":          "PHASE2_RESTING_PARTIAL_CANCEL_RECONCILED",
                "position_id":   pos.position_id,
                "asset":         pos.asset,
                "order_id":      order_id,
                "filled_size":   round(filled_size, 6),
                "avg_price":     avg_price,
                "cancel_reason": reason,
                "partial_hedge": True,
            })

        else:
            # Clean cancel — no partial fill
            pos.p2_resting_order_id = ""
            pos.p2_order_id         = ""
            pos.phase               = BracketPhase.PHASE1_FILLED
            self._audit({
                "type":          "PHASE2_RESTING_CANCELLED_CLEAN",
                "position_id":   pos.position_id,
                "asset":         pos.asset,
                "order_id":      order_id,
                "cancel_reason": reason,
            })

    async def _cancel_order(
        self, order_id: str, pos: BracketPosition, reason: str = ""
    ) -> None:
        """Attempt to cancel an open order.  Logs but does not raise on failure."""
        if not order_id:
            return
        try:
            await self._client.cancel_order(order_id)
            logger.info(
                "BracketExecutor: cancelled order  order_id={}  reason={}",
                order_id, reason,
            )
        except Exception as exc:
            # Common: order already filled or expired — not an error
            logger.debug(
                "BracketExecutor: cancel order_id={} failed (likely already settled): {}",
                order_id, exc,
            )

    # ================================================================== #
    # Public accessors — for reporting and external monitoring
    # ================================================================== #

    def active_positions(self) -> list[BracketPosition]:
        """Positions still open (orders live or awaiting window close)."""
        return [
            p for p in self._positions.values()
            if p.phase in (
                BracketPhase.PHASE1_PENDING,
                BracketPhase.PHASE1_FILLED,
                BracketPhase.PHASE2_PENDING,
                BracketPhase.BRACKET_COMPLETE,   # both legs filled, window not yet closed
            )
        ]

    def session_pnl_usd(self) -> float:
        return sum(p.actual_pnl_usd for p in self._positions.values())

    def session_summary(self) -> dict:
        all_p     = list(self._positions.values())
        settled   = [p for p in all_p if p.phase in (
            BracketPhase.BRACKET_SETTLED,
            BracketPhase.PHASE1_ONLY_CLOSED,
            BracketPhase.CANCELLED,
        )]
        brackets  = [p for p in settled if p.phase == BracketPhase.BRACKET_SETTLED]
        p1_only   = [p for p in settled if p.phase == BracketPhase.PHASE1_ONLY_CLOSED]
        wins      = [p for p in p1_only  if p.actual_pnl_usd > 0]
        return {
            "total_positions":   len(all_p),
            "active":            len(self.active_positions()),
            "settled":           len(settled),
            "brackets_complete": len(brackets),
            "phase1_only":       len(p1_only),
            "phase1_wins":       len(wins),
            "phase1_losses":     len(p1_only) - len(wins),
            "session_pnl_usd":   round(self.session_pnl_usd(), 4),
        }

    def take_window_summary(self, window_ts: int, asset: str) -> dict[str, Any] | None:
        """Return and clear the cached execution summary for one closed window."""
        return self._closed_window_summaries.pop((window_ts, asset), None)

    # ================================================================== #
    # Audit log
    # ================================================================== #

    def _audit(self, record: dict) -> None:
        record.setdefault("ts", time.time())
        record.setdefault("ts_iso", datetime.now(timezone.utc).isoformat())
        try:
            with self._audit_path.open("a") as fh:
                fh.write(json.dumps(record) + "\n")
        except Exception as exc:
            logger.error("BracketExecutor: audit write failed: {}", exc)

    def _store_window_summary(self, pos: BracketPosition) -> None:
        """Cache a compact execution summary for report rendering."""
        self._closed_window_summaries[(pos.window_ts, pos.asset)] = {
            "execution_mode": self.execution_mode,
            "position_id": pos.position_id,
            "event_id": pos.event_id,
            "asset": pos.asset,
            "window_ts": pos.window_ts,
            "phase": pos.phase.value,
            "signal_side": pos.momentum_side,
            "signal_price": pos.signal_price,
            "signal_entry_model": pos.entry_model,
            "phase1_filled": bool(
                pos.p1_fill_price
                or pos.phase not in {BracketPhase.PHASE1_PENDING, BracketPhase.CANCELLED}
            ),
            "phase2_filled": bool(
                pos.p2_fill_price
                or pos.phase in {BracketPhase.BRACKET_COMPLETE, BracketPhase.BRACKET_SETTLED}
            ),
            "hard_exited": pos.phase == BracketPhase.HARD_EXITED,
            "hard_exit_reason": pos.hard_exit_reason,
            "early_exit_partial_reason": pos.early_exit_partial_reason,
            "hard_exit_attempted": pos.hard_exit_attempted,
            "hard_exit_fill_price": pos.hard_exit_fill_price,
            "hard_exit_filled_shares": pos.hard_exit_filled_shares,
            "cancelled": pos.phase == BracketPhase.CANCELLED,
            "actual_pnl_usd": pos.actual_pnl_usd,
            "p1_shares": pos.p1_initial_shares,
            "p1_remaining_shares": pos.p1_shares,
            "p1_fill_price": pos.p1_fill_price or pos.p1_price,
            "p2_fill_price": pos.p2_fill_price or pos.p2_price,
            "p1_order_id": pos.p1_order_id,
            "p2_order_id": pos.p2_order_id,
            "hard_exit_order_ids": list(pos.hard_exit_order_ids),
            "safe_opposite_price": pos.safe_opposite_price,
            "min_opposite_price": pos.min_opposite_price,
            "dipped_below_safe_price": pos.dipped_below_safe_price,
            "phase2_reclaim_seen": bool(
                pos.p2_last_attempt_ts > 0 or pos.p2_price > 0 or pos.p2_fill_price > 0
            ),
            "phase2_order_attempted": bool(pos.p2_last_attempt_ts > 0),
            "phase2_attempt_price": (
                pos.p2_price
                or (pos.safe_opposite_price if pos.p2_last_attempt_ts > 0 else 0.0)
            ),
            "p2_partial_filled_shares": pos.p2_partial_filled_shares,
            "p2_partial_fill_price":    pos.p2_partial_fill_price,
            # ── Tuning diagnostics ─────────────────────────────────────
            "signal_minutes_remaining": pos.signal_minutes_remaining,
            "p2_armed":          pos.safe_opposite_price > 0,
            "p2_breached":       pos.dipped_below_safe_price,
            "p2_resting_posted": pos.p2_resting_posted,
        }
