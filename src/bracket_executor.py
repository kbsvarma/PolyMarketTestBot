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
import re
import time
import uuid
from collections import deque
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
    p2_last_attempt_peak_momentum_price: float = 0.0
    p2_last_attempt_was_tightened: bool = False
    p2_later_runner_rearmed: bool = False
    p2_later_runner_rearm_used: bool = False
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
    phase1_reached_momentum_price: float = 0.0
    phase2_reached_momentum_price: float = 0.0
    reversal_peak_momentum_price: float = 0.0
    reversal_momentum_price: float = 0.0
    reversal_action: str = ""
    reversal_action_attempt_price: float = 0.0
    reversal_action_fill_price: float = 0.0

    # ── Tuning diagnostics ───────────────────────────────────────────────
    signal_minutes_remaining: float = 0.0   # minutes left in window when signal fired (entry filter calibration)
    # Signal quality snapshot — captured from BracketSignalEvent at position creation.
    # Logged on every exit event so we can correlate entry quality with outcome.
    signal_lag_gap:           float = 0.0   # GBM implied - actual price (positive = favourable lag)
    signal_chop_score:        float = 0.0   # 0.0 (choppy) → 1.0 (clean directional move)
    signal_asset_move_pct:    float = 0.0   # BTC % move from window open at signal time
    signal_asset_open:        float = 0.0   # BTC/ETH price at window open (price-to-beat)
    signal_asset_current:     float = 0.0   # BTC/ETH spot when the signal fired
    signal_opposite_price:    float = 0.0   # opposite-side ask at signal time
    signal_momentum_ask_size: float = 0.0   # momentum-side book depth (shares) at signal time
    signal_implied_price:     float = 0.0   # GBM fair-value estimate for momentum side
    p2_resting_posted:        bool  = False  # True if a GTC resting P2 order was ever successfully posted

    # ── Resting stop-loss sell ────────────────────────────────────────────
    # When stop_loss_resting_enabled=True, instead of FOK stepping down we
    # post a single GTC sell at the stop price and wait for a buyer.
    # Cancelled automatically if price recovers above stop_loss_cancel_recovery_price.
    stop_loss_resting_order_id: str   = ""    # non-empty while GTC sell is live
    stop_loss_resting_price:    float = 0.0   # price the GTC sell was posted at
    stop_loss_resting_posted_at: float = 0.0  # timestamp when the resting sell was posted

    # ── Token settlement window ───────────────────────────────────────────
    # Polymarket ERC-1155 tokens take ~90-120s to credit on-chain after a FOK
    # buy. Sells fail during this window. We block sell exits and run the
    # settlement hedge instead. No API polling — set purely by elapsed time
    # since p1_filled_at >= _SETTLEMENT_WINDOW_SECONDS.
    p1_sell_ready:      bool  = False  # True once settlement window has elapsed
    p1_sell_ready_secs: float = 0.0   # seconds from fill to window-clear (diagnostics)
    p2_filled_at:       float = 0.0   # timestamp when the opposite leg actually filled
    p2_sell_ready:      bool  = False  # True once the opposite leg is sellable
    p2_sell_ready_secs: float = 0.0
    p2_remaining_shares: float = 0.0   # remaining live opposite-side shares after post-bracket trims

    # ── Settlement hedge ──────────────────────────────────────────────────
    # When tokens haven't settled (p1_sell_ready=False) and price moves against
    # us, we buy the OPPOSITE side instead of trying to sell. This creates a
    # delta-neutral bracket that settles at exactly (1.00 - entry - hedge) per
    # share — a capped, predictable loss instead of a catastrophic binary loss.
    # Buying uses USDC (always available), so it works during the settlement gap.
    settlement_hedge_triggered:       bool  = False
    settlement_hedge_fill_price:      float = 0.0
    settlement_hedge_filled_shares:   float = 0.0
    settlement_hedge_last_attempt_ts: float = 0.0

    # ── Rescue bracket (downside protection) ──────────────────────────────
    # When momentum-side price falls rescue_trigger_drop_cents below entry,
    # start buying the OPPOSITE side with USDC (immediate — no wallet delay)
    # in tranches until the position is balanced (rescue_filled_shares ≈ p1_shares).
    # Unlike settlement hedge (token-window only), rescue fires any time.
    # Unlike Phase 2 (profit-lock only), rescue accepts a capped loss.
    # Bracket cost = P1 + avg_rescue; max loss = (cost - 1.0) × shares.
    rescue_triggered:         bool  = False  # True once drop threshold confirmed (after confirm window)
    rescue_threshold_hit_at:  float = 0.0   # timestamp when price first crossed the drop threshold
    rescue_triggered_at:      float = 0.0   # timestamp when rescue_triggered first became True
    rescue_filled_at:         float = 0.0   # timestamp when rescue fill completed (RESCUE_COMPLETE)
    rescue_filled_shares:     float = 0.0   # total opposite shares rescued so far
    rescue_weighted_cost:     float = 0.0   # sum(price × shares) for weighted avg
    rescue_last_attempt_ts:   float = 0.0   # cooldown tracker between retry attempts
    rescue_sell_pending_order_id: str = ""  # ambiguous/in-flight rescue sell awaiting reconciliation
    rescue_sell_pending_shares: float = 0.0
    rescue_sell_pending_price: float = 0.0
    rescue_buy_pending_client_order_id: str = ""  # ambiguous/in-flight rescue buy awaiting reconciliation
    rescue_buy_pending_shares: float = 0.0
    rescue_buy_pending_price: float = 0.0
    rescue_sell_attempt_count: int = 0

    # ── Runner state machine ──────────────────────────────────────────────
    # New proof-line design: isolates the runner strategy from Phase 2 markers.
    # runner_proof_threshold_cents > 0 enables the state machine (safe default=0).
    runner_proved:             bool  = False  # True once price reached entry + proof_threshold
    runner_proof_price:        float = 0.0   # entry + runner_proof_threshold_cents (set at fill)
    runner_sos_triggered:      bool  = False  # True only when SOS exit COMPLETED (not just attempted)
    runner_sos_reason:         str   = ""     # first SOS reason that armed the sell path
    runner_sos_triggered_at:   float = 0.0   # timestamp when SOS first armed
    runner_sos_last_attempt_ts: float = 0.0  # cooldown: timestamp of last SOS attempt (allows retry)
    runner_sos_sell_attempts:  int   = 0     # bounded retry counter — give up after MAX attempts
    runner_sell_first_attempt_ts: float = 0.0  # ts of first sell attempt (for T+30s bounded window)
    runner_sell_filled_at:     float = 0.0   # timestamp when runner sell fully closed the position
    rescue_sell_hold_only: bool = False
    rescue_sell_attempt_timestamps: Any = field(default_factory=lambda: deque(maxlen=20))
    proven_runner_hard_exit_breach_at: float = 0.0
    # True when the initial gap at rescue detection was >= rescue_deep_cross_ceiling_bypass_cents.
    # When set, the price ceiling check is bypassed entirely — we execute at whatever the
    # market offers rather than waiting indefinitely while unhedged.
    rescue_deep_cross:        bool  = False
    rescue_sell_fail_count:   int   = 0    # consecutive failed rescue sell attempts (for nuclear fallback)

    # ── Post-bracket optimizer ───────────────────────────────────────────
    # Only active after BRACKET_COMPLETE, and only behind explicit feature
    # flags. This layer must never interfere with normal momentum / rescue
    # flow before the bracket is actually locked.
    post_bracket_harvest_attempted: bool = False
    post_bracket_harvest_action: str = ""

    # ── BTC tick buffer (for early rescue / Phase 2 BTC-lead detection) ──────
    # Stores (timestamp, btc_price) tuples from each poll cycle once Phase 1
    # fills.  Used by _btc_consecutive_adverse_ticks() to detect 3+ ticks of
    # sustained directional BTC movement before Polymarket reprices — lets us
    # fire rescue / Phase 2 during the BTC-Polymarket lag window.
    btc_tick_buffer: Any = field(default_factory=lambda: deque(maxlen=50))
    # Tracks whether the BTC-based early rescue has already been triggered so
    # the Polymarket confirmation block is bypassed exactly once.
    btc_rescue_early_fired:  bool = False
    # Snapshot of opposite_ask at the moment BTC early rescue was detected.
    # Used as the fill-price ceiling on the FIRST rescue attempt so we capture
    # the BTC-leads-Polymarket timing advantage instead of filling at whatever
    # the book shows 0.5s later on the next poll.
    # Falls back to rescue_max_no_price on subsequent attempts if first fails.
    btc_rescue_opp_ask_snapshot: float = 0.0
    # Tracks whether the BTC-based Phase 2 reversal has already been fired.
    btc_phase2_reversal_fired: bool = False

    # ── Confidence score ─────────────────────────────────────────────────
    confidence_score: int = 5     # 1–10 composite score computed at signal time

    # ── Outcome (filled at window close) ─────────────────────────────────
    outcome:        str   = ""    # "YES_WINS" | "NO_WINS" | "UNKNOWN"
    actual_pnl_usd: float = 0.0


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------

class BracketExecutor:
    _VISIBLE_BALANCE_SAFETY_BUFFER_SHARES: float = 0.0005
    """
    Converts BracketSignalEvents into real Polymarket orders and manages
    the complete bracket position lifecycle.

    Called from run_bracket_signal_observer() via three hooks:

        await executor.on_signal(event)              # signal fires → Phase 1
        await executor.tick(asset, yes_ask, no_ask)  # every 1s → P1 fill + P2 trigger
        await executor.on_window_close(ts, asset, yes_won)  # window rolls → settle
    """

    _P2_RETRY_COOLDOWN = 15.0   # seconds between Phase 2 retry attempts per position
    _BUY_TAKER_IMMEDIATE_MAX_ATTEMPTS = 4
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

        # Resolve audit path relative to project root (parent of src/), not CWD.
        # This prevents JSONL going to a wrong location when bot is started from
        # a worktree or different working directory.
        _raw_audit = Path(cfg.bracket_audit_log_path)
        if _raw_audit.is_absolute():
            audit_path = _raw_audit
        else:
            audit_path = Path(__file__).parent.parent / _raw_audit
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
    def _reported_filled_size(
        payload: dict[str, Any],
        fallback_size: float = 0.0,
        *,
        cap_to_fallback: bool = True,
    ) -> float:
        try:
            filled_size = float(payload.get("filled_size") or 0.0)
        except (TypeError, ValueError):
            filled_size = 0.0
        if filled_size > 1e-6:
            # Cap by fallback_size (executable_shares) so a second partial-fill
            # attempt can never report more shares than we submitted.
            if cap_to_fallback and fallback_size > 1e-6:
                filled_size = min(filled_size, fallback_size)
            return filled_size
        return max(float(fallback_size or 0.0), 0.0)

    @staticmethod
    def _sell_filled_shares(
        payload: dict[str, Any],
        fill_price: float,
        submitted_size: float,
    ) -> float:
        """Extract actual shares filled for a SELL order.

        Polymarket FOK sell responses return USDC proceeds in ``filled_size``
        (the ``takerAmount`` — what you receive when you sell tokens), NOT the
        token/share count.  A sell of 5 shares at 0.37 returns ``filled_size=1.90``
        (USD), not ``filled_size=5.0``.

        Resolution order:
          1. Sum ``ordersFilled[*].size`` from the raw response — these are
             always in share/token units for both buy and sell orders.
          2. Fallback: divide the USDC proceeds by the actual fill price to
             back-compute the share count.
          3. Last resort: assume the full submitted size was filled.
        """
        raw = payload.get("raw") if isinstance(payload.get("raw"), dict) else {}
        for source in (payload, raw):
            fills = (
                source.get("ordersFilled")
                or source.get("fills")
                or source.get("trades")
                or []
            )
            if fills and isinstance(fills, list):
                total: float = 0.0
                for fill in fills:
                    if not isinstance(fill, dict):
                        continue
                    try:
                        total += float(fill.get("size") or 0.0)
                    except (TypeError, ValueError):
                        pass
                if total > 1e-6:
                    # Allow a tiny overshoot (price improvement can credit more
                    # tokens than the nominal order size).
                    return round(min(total, submitted_size + 0.5), 6)

        # Fallback: payload has no ordersFilled list.  filled_size may be
        # either (a) share count [FAK/partial fills, or some API versions] or
        # (b) USDC proceeds [Polymarket FOK sell takerAmount].  Determine which
        # by picking the interpretation whose result is *closer* to submitted_size.
        raw_filled = float(payload.get("filled_size") or 0.0)
        if raw_filled > 0:
            if fill_price > 1e-6:
                implied_shares = raw_filled / fill_price
                # If treating raw_filled as USDC proceeds yields a value much
                # closer to submitted_size than raw_filled itself does, the API
                # returned proceeds; otherwise the field already holds shares.
                err_as_shares = abs(raw_filled - submitted_size)
                err_as_usdc   = abs(implied_shares - submitted_size)
                if err_as_usdc < err_as_shares:
                    # raw_filled is USDC proceeds — convert to shares
                    return round(min(implied_shares, submitted_size + 0.5), 6)
            # raw_filled is already a share count
            return round(min(raw_filled, submitted_size + 0.5), 6)

        # Last resort: assume fully filled.
        return submitted_size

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

    @staticmethod
    def _phase1_liquidity_fallback_size(
        primary_shares: float,
        fallback_shares: float,
        min_shares: float,
    ) -> float:
        primary = round(max(float(primary_shares or 0.0), 0.0), 3)
        fallback = round(max(float(fallback_shares or 0.0), 0.0), 3)
        minimum = round(max(float(min_shares or 0.0), 0.0), 3)
        if fallback <= 0.0:
            return 0.0
        if fallback + 1e-9 < minimum:
            return 0.0
        if fallback + 1e-9 >= primary:
            return 0.0
        return fallback

    @staticmethod
    def _should_trigger_phase1_liquidity_fallback(*, status: str = "", error: str = "") -> bool:
        normalized = (status or "").upper()
        text = (error or "").lower()
        if normalized == "DEPTH_TOO_THIN":
            return True
        if (
            "no orders found to match with fak order" in text
            or "fak orders are partially filled or killed if no match is found" in text
        ):
            return True
        if "fully filled or killed" in text or "couldn't be fully filled" in text:
            return True
        if normalized in {"CANCELLED", "EXPIRED"}:
            return True
        return False

    def _proven_runner_floor(self, entry: float) -> float:
        return max(
            float(getattr(self._cfg, "hard_exit_stop_price", 0.0) or 0.0),
            round(
                entry - float(getattr(self._cfg, "crossback_stop_buffer", 0.0) or 0.0),
                6,
            ),
        )

    def _runner_state_machine_enabled(self) -> bool:
        return float(getattr(self._cfg, "runner_proof_threshold_cents", 0.0) or 0.0) > 0.0

    def _rebuild_window_entry_count(self, asset: str, window_open_ts: int) -> int:
        """
        Recover same-window entry count after a process restart.

        Phase-1 entry limits are enforced in-memory during a normal run. On a
        mid-window restart, rebuild that count from persisted Phase-1 order
        audit records so a new process cannot open a second position in the
        same window by mistake.
        """
        window_key = f"{asset}_{window_open_ts}"
        current = int(self._window_entry_count.get(window_key, 0) or 0)
        if current > 0:
            return current

        seen_position_ids = {
            str(pos.position_id)
            for pos in self._positions.values()
            if pos.asset == asset and int(pos.window_ts) == int(window_open_ts)
        }

        try:
            if self._audit_path.exists():
                with self._audit_path.open() as fh:
                    for raw_line in fh:
                        raw_line = raw_line.strip()
                        if not raw_line:
                            continue
                        try:
                            record = json.loads(raw_line)
                        except Exception:
                            continue
                        if record.get("type") != "PHASE1_ORDER_PLACED":
                            continue
                        if record.get("asset") != asset:
                            continue
                        try:
                            record_window_ts = int(record.get("window_ts") or 0)
                        except (TypeError, ValueError):
                            continue
                        if record_window_ts != int(window_open_ts):
                            continue
                        position_id = str(
                            record.get("position_id")
                            or record.get("event_id")
                            or ""
                        ).strip()
                        if position_id:
                            seen_position_ids.add(position_id)
        except Exception as exc:
            logger.warning(
                "BracketExecutor: failed to rebuild window entry count  asset={} window={} err={}",
                asset,
                window_open_ts,
                exc,
            )
            return current

        rebuilt = len(seen_position_ids)
        if rebuilt > current:
            self._window_entry_count[window_key] = rebuilt
            logger.warning(
                "BracketExecutor: rebuilt window entry count after restart  asset={} window={} count={}",
                asset,
                window_open_ts,
                rebuilt,
            )
        return rebuilt

    def _is_proven_runner(self, pos: BracketPosition, entry: float) -> bool:
        if pos.safe_opposite_price > 0:
            return True
        min_favourable = float(
            getattr(self._cfg, "runner_profit_lock_min_favorable_cents", 0.08) or 0.08
        )
        return (
            pos.peak_momentum_price > 0
            and (pos.peak_momentum_price - entry) >= min_favourable
        )

    def _phase2_peak_reversal_threshold(self, pos: BracketPosition) -> float:
        fallback = float(getattr(self._cfg, "phase2_peak_reversal_cents", 0.03) or 0.03)
        if pos.phase2_tightened:
            tightened = float(
                getattr(self._cfg, "phase2_ideal_peak_reversal_cents", 0.0) or 0.0
            )
            return tightened if tightened > 0.0 else fallback
        safe_only = float(
            getattr(self._cfg, "phase2_safe_peak_reversal_cents", 0.0) or 0.0
        )
        return safe_only if safe_only > 0.0 else fallback

    @staticmethod
    def _phase2_attempt_open(pos: BracketPosition) -> bool:
        return pos.p2_last_attempt_ts <= 0 or pos.p2_later_runner_rearmed

    def _maybe_rearm_phase2_after_later_runner(self, pos: BracketPosition) -> None:
        if pos.p2_last_attempt_ts <= 0:
            return
        if pos.p2_later_runner_rearmed or pos.p2_later_runner_rearm_used:
            return
        if pos.phase != BracketPhase.PHASE1_FILLED:
            return
        if pos.p2_fill_price > 0 or pos.p2_partial_filled_shares > 0 or pos.p2_resting_order_id:
            return

        peak_extension = max(
            float(
                getattr(
                    self._cfg,
                    "phase2_later_runner_rearm_peak_extension_cents",
                    0.05,
                )
                or 0.05
            ),
            0.0,
        )
        upgraded_to_ideal = pos.phase2_tightened and not pos.p2_last_attempt_was_tightened
        improved_peak = (
            pos.peak_momentum_price > 0
            and pos.p2_last_attempt_peak_momentum_price > 0
            and pos.peak_momentum_price >= (pos.p2_last_attempt_peak_momentum_price + peak_extension)
        )
        if not (upgraded_to_ideal or improved_peak):
            return

        pos.p2_later_runner_rearmed = True
        pos.p2_later_runner_rearm_used = True
        pos.btc_phase2_reversal_fired = False
        logger.info(
            "BracketExecutor: re-arming Phase 2 after stronger runner  asset={}  "
            "tightened_upgrade={}  improved_peak={}  prior_peak={:.4f}  current_peak={:.4f}  "
            "position_id={}",
            pos.asset,
            upgraded_to_ideal,
            improved_peak,
            pos.p2_last_attempt_peak_momentum_price,
            pos.peak_momentum_price,
            pos.position_id,
        )
        self._audit({
            "type": "PHASE2_REARMED_LATER_RUNNER",
            "position_id": pos.position_id,
            "asset": pos.asset,
            "upgraded_to_ideal": upgraded_to_ideal,
            "improved_peak": improved_peak,
            "prior_attempt_peak_momentum_price": round(pos.p2_last_attempt_peak_momentum_price, 6),
            "current_peak_momentum_price": round(pos.peak_momentum_price, 6),
            "prior_attempt_was_tightened": pos.p2_last_attempt_was_tightened,
            "current_was_tightened": pos.phase2_tightened,
            "execution_mode": self.execution_mode,
            "ts": time.time(),
            "ts_iso": datetime.utcnow().isoformat() + "+00:00",
        })

    def _hold_proven_runner_against_expensive_opposite(
        self,
        pos: BracketPosition,
        *,
        entry: float,
        momentum_ask: float,
        opposite_ask: float,
        context: str,
    ) -> bool:
        cap = float(getattr(self._cfg, "proven_runner_opposite_cap", 0.0) or 0.0)
        if cap <= 0 or momentum_ask <= 0 or opposite_ask <= 0:
            return False
        if not self._is_proven_runner(pos, entry):
            return False
        floor_price = self._proven_runner_floor(entry)
        if momentum_ask < floor_price or opposite_ask <= cap:
            return False

        favourable_move = max(0.0, pos.peak_momentum_price - entry)
        logger.info(
            "BracketExecutor: 🧷 proven runner hold — suppressing {}  asset={}  "
            "entry={:.4f}  peak={:.4f}  now={:.4f}  floor={:.4f}  opposite_ask={:.4f}  "
            "opp_cap={:.4f}  safe_y={:.4f}  favourable={:.4f}  position_id={}",
            context,
            pos.asset,
            entry,
            pos.peak_momentum_price,
            momentum_ask,
            floor_price,
            opposite_ask,
            cap,
            pos.safe_opposite_price,
            favourable_move,
            pos.position_id,
        )
        self._audit({
            "type": "PROVEN_RUNNER_HOLD",
            "position_id": pos.position_id,
            "asset": pos.asset,
            "context": context,
            "entry_price": round(entry, 4),
            "peak_momentum_price": round(pos.peak_momentum_price, 4),
            "momentum_now": round(momentum_ask, 4),
            "floor_price": round(floor_price, 4),
            "opposite_ask": round(opposite_ask, 4),
            "opposite_cap": round(cap, 4),
            "safe_opposite_price": round(pos.safe_opposite_price, 4),
            "favourable_move": round(favourable_move, 4),
            "execution_mode": self.execution_mode,
            "ts": time.time(),
            "ts_iso": datetime.utcnow().isoformat() + "+00:00",
        })
        return True

    def _rescue_emergency_cap(self) -> float:
        strict_cap = float(getattr(self._cfg, "rescue_max_no_price", 0.65) or 0.65)
        emergency_cap = float(
            getattr(self._cfg, "rescue_emergency_pre_sell_cap", 0.0) or 0.0
        )
        return max(strict_cap, emergency_cap)

    def _rescue_catastrophe_cap(self) -> float:
        emergency_cap = self._rescue_emergency_cap()
        catastrophe_cap = float(
            getattr(self._cfg, "rescue_pre_sell_catastrophe_cap", 0.0) or 0.0
        )
        return max(emergency_cap, catastrophe_cap)

    def _rescue_post_unlock_grace_seconds(self) -> float:
        return float(
            getattr(self._cfg, "rescue_post_sell_ready_grace_seconds", 0.0) or 0.0
        )

    def _rescue_unlock_elapsed(self, pos: BracketPosition, now_ts: float) -> float:
        if pos.p1_filled_at <= 0:
            return float("inf")
        return max(0.0, now_ts - (pos.p1_filled_at + self._SETTLEMENT_WINDOW_SECONDS))

    def _rescue_in_post_unlock_grace(self, pos: BracketPosition, now_ts: float) -> bool:
        if not pos.p1_sell_ready:
            return False
        grace_seconds = self._rescue_post_unlock_grace_seconds()
        if grace_seconds <= 0:
            return False
        return self._rescue_unlock_elapsed(pos, now_ts) <= grace_seconds

    def _rescue_catastrophe_active(self, pos: BracketPosition, now_ts: float) -> bool:
        catastrophe_cap = float(
            getattr(self._cfg, "rescue_pre_sell_catastrophe_cap", 0.0) or 0.0
        )
        if catastrophe_cap <= self._rescue_emergency_cap():
            return False
        last_seconds = float(
            getattr(self._cfg, "rescue_pre_sell_catastrophe_last_seconds", 0.0) or 0.0
        )
        if last_seconds <= 0 or pos.p1_filled_at <= 0:
            return False

        if not pos.p1_sell_ready:
            time_until_unlock = max(
                0.0,
                (pos.p1_filled_at + self._SETTLEMENT_WINDOW_SECONDS) - now_ts,
            )
            return time_until_unlock <= last_seconds

        return self._rescue_in_post_unlock_grace(pos, now_ts)

    def _full_washout_floor_per_share(self, entry: float) -> float:
        if entry <= 0:
            return float("-inf")
        return round(
            -entry * (1.0 + taker_fee(entry, category="crypto price")),
            6,
        )

    def _max_opposite_price_for_floor_per_share(self, entry: float, min_floor: float) -> float:
        if entry <= 0:
            return 0.0
        best = 0.0
        for cents in range(1, 100):
            price = round(cents / 100.0, 2)
            if self._projected_bracket_floor_per_share(entry, price) >= min_floor - 1e-9:
                best = price
        return best

    def _rescue_pre_sell_catastrophe_override(
        self,
        *,
        pos: BracketPosition,
        entry: float,
        opposite_ask: float,
    ) -> dict[str, float] | None:
        if pos.p1_sell_ready:
            return None
        max_loss_per_share = float(
            getattr(self._cfg, "rescue_pre_sell_catastrophe_max_loss_per_share", 0.0) or 0.0
        )
        min_improvement_per_share = float(
            getattr(self._cfg, "rescue_pre_sell_catastrophe_min_improvement_per_share", 0.0) or 0.0
        )
        if max_loss_per_share <= 0 or min_improvement_per_share <= 0 or opposite_ask <= 0:
            return None

        catastrophe_floor = -abs(max_loss_per_share)
        projected_floor_now = self._projected_bracket_floor_per_share(entry, opposite_ask)
        if projected_floor_now < catastrophe_floor - 1e-9:
            return None

        full_washout_floor = self._full_washout_floor_per_share(entry)
        if projected_floor_now < full_washout_floor + min_improvement_per_share - 1e-9:
            return None

        hard_ceiling = self._max_opposite_price_for_floor_per_share(entry, catastrophe_floor)
        if hard_ceiling <= 0 or opposite_ask > hard_ceiling + 1e-9:
            return None

        return {
            "hard_ceiling": hard_ceiling,
            "catastrophe_floor": catastrophe_floor,
            "projected_floor_now": projected_floor_now,
            "full_washout_floor": full_washout_floor,
            "min_improvement_per_share": min_improvement_per_share,
        }

    def _bracket_budget_enabled(self) -> bool:
        return bool(getattr(self._cfg, "bracket_budget_enabled", False))

    def _projected_bracket_floor_per_share(self, p1_price: float, p2_price: float) -> float:
        if p1_price <= 0 or p2_price <= 0:
            return float("-inf")
        return round(
            1.0
            - p1_price * (1.0 + taker_fee(p1_price, category="crypto price"))
            - p2_price * (1.0 + taker_fee(p2_price, category="crypto price")),
            6,
        )

    def _build_bounded_buy_taker_attempt_prices(
        self,
        *,
        first_price: float,
        hard_ceiling: float,
        step: float,
        shares: float,
        min_notional: float,
        max_attempts: int | None = None,
    ) -> list[float]:
        attempt_limit = max(int(max_attempts or self._BUY_TAKER_IMMEDIATE_MAX_ATTEMPTS), 1)
        first_price = round(max(float(first_price or 0.0), 0.01), 4)
        hard_ceiling = round(min(0.99, max(float(hard_ceiling or 0.0), first_price)), 4)
        step = max(float(step or 0.0), 0.0)

        prices: list[float] = []
        current = first_price
        for _ in range(attempt_limit):
            if round(shares * current, 4) >= min_notional and (not prices or current > prices[-1] + 1e-6):
                prices.append(current)
            if current >= hard_ceiling - 1e-6:
                break
            next_price = hard_ceiling if step <= 0 else min(hard_ceiling, round(current + step, 4))
            if next_price <= current + 1e-6:
                break
            current = next_price

        if prices and prices[-1] < hard_ceiling - 1e-6 and len(prices) < attempt_limit:
            if round(shares * hard_ceiling, 4) >= min_notional:
                prices.append(hard_ceiling)
        elif not prices and round(shares * hard_ceiling, 4) >= min_notional:
            prices.append(hard_ceiling)

        return prices

    def _rescue_budget_floor_per_share(
        self,
        *,
        emergency_mode: bool,
        catastrophe_mode: bool,
    ) -> float:
        if catastrophe_mode:
            return float(
                getattr(self._cfg, "rescue_catastrophe_budget_min_floor_per_share", -1.0)
                or -1.0
            )
        if emergency_mode:
            return float(
                getattr(self._cfg, "rescue_emergency_budget_min_floor_per_share", -1.0)
                or -1.0
            )
        return float(
            getattr(self._cfg, "rescue_budget_min_floor_per_share", -1.0) or -1.0
        )

    def _phase0_early_hedge_enabled(self) -> bool:
        return bool(getattr(self._cfg, "phase0_early_hedge_enabled", False))

    def _phase0_early_hedge_trigger_price(self, entry: float) -> float:
        buffer_cents = float(
            getattr(self._cfg, "phase0_early_hedge_buffer_cents", 0.0) or 0.0
        )
        return round(max(0.01, entry - buffer_cents), 6)

    def _phase0_early_hedge_budget_floor_per_share(self) -> float:
        return float(
            getattr(self._cfg, "phase0_early_hedge_min_floor_per_share", -0.10) or -0.10
        )

    def _phase0_early_hedge_disaster_floor_per_share(self) -> float:
        return float(
            getattr(self._cfg, "rescue_catastrophe_budget_min_floor_per_share", -0.15) or -0.15
        )

    def _phase2_reversal_budget_floors(self, pos: BracketPosition) -> list[float]:
        base_floor = float(
            getattr(self._cfg, "phase2_budget_min_floor_per_share", 0.0) or 0.0
        )
        if not bool(getattr(self._cfg, "phase2_reversal_budget_ladder_enabled", False)):
            return [base_floor]

        flat_floor = float(
            getattr(self._cfg, "phase2_reversal_flat_floor_per_share", 0.0) or 0.0
        )
        loss_floor = float(
            getattr(
                self._cfg,
                "phase2_reversal_ideal_loss_floor_per_share"
                if pos.phase2_tightened
                else "phase2_reversal_safe_loss_floor_per_share",
                0.0,
            )
            or 0.0
        )

        floors: list[float] = []
        for floor in (base_floor, flat_floor, loss_floor):
            if any(abs(floor - existing) < 1e-9 for existing in floors):
                continue
            floors.append(float(floor))
        return floors

    async def _place_phase2_reversal_ladder(
        self,
        pos: BracketPosition,
        y_price: float,
        fok_ceiling: float,
        *,
        attempt_context: str,
    ) -> str:
        floors = self._phase2_reversal_budget_floors(pos)
        last_outcome = "NOT_ATTEMPTED"

        for idx, floor in enumerate(floors):
            context = attempt_context if idx == 0 else f"{attempt_context}_L{idx}"
            outcome = await self._place_phase2(
                pos,
                y_price,
                fok_ceiling,
                budget_min_floor_override=floor,
                attempt_context=context,
            )
            last_outcome = outcome
            if outcome in {"ORDER_PLACED", "BRACKET_COMPLETE", "PARTIAL_FILLED"}:
                return outcome
            if idx + 1 < len(floors) and outcome in {"BUDGET_BLOCKED", "NOT_FILLED", "NOT_ATTEMPTED"}:
                next_floor = floors[idx + 1]
                logger.info(
                    "BracketExecutor: Phase 2 reversal ladder stepping down  "
                    "asset={}  position_id={}  context={}  floor={:.4f}->{:.4f}  "
                    "outcome={}  tightened={}",
                    pos.asset,
                    pos.position_id,
                    attempt_context,
                    floor,
                    next_floor,
                    outcome,
                    pos.phase2_tightened,
                )
                self._audit({
                    "type": "PHASE2_REVERSAL_LADDER_STEP",
                    "position_id": pos.position_id,
                    "asset": pos.asset,
                    "attempt_context": attempt_context,
                    "from_floor_per_share": floor,
                    "to_floor_per_share": next_floor,
                    "prior_outcome": outcome,
                    "phase2_tightened": pos.phase2_tightened,
                    "execution_mode": self.execution_mode,
                    "ts": time.time(),
                    "ts_iso": datetime.utcnow().isoformat() + "+00:00",
                })
                continue
            return outcome

        return last_outcome

    def _record_reversal_snapshot(
        self,
        pos: BracketPosition,
        *,
        momentum_price: float,
        action: str,
        attempt_price: float,
    ) -> None:
        pos.reversal_peak_momentum_price = round(float(pos.peak_momentum_price or 0.0), 6)
        pos.reversal_momentum_price = round(max(float(momentum_price or 0.0), 0.0), 6)
        pos.reversal_action = action
        pos.reversal_action_attempt_price = round(max(float(attempt_price or 0.0), 0.0), 6)

    @staticmethod
    def _prune_attempt_timestamps(buf: deque, now_ts: float, window_seconds: float) -> None:
        while buf and (now_ts - float(buf[0])) > window_seconds:
            buf.popleft()

    def _clear_rescue_sell_tracking(self, pos: BracketPosition) -> None:
        pos.rescue_sell_fail_count = 0
        pos.rescue_sell_attempt_count = 0
        pos.rescue_sell_hold_only = False
        pos.rescue_sell_attempt_timestamps.clear()

    @staticmethod
    def _rescue_buy_client_order_id(pos: BracketPosition) -> str:
        tranche = int(round(float(pos.rescue_filled_shares or 0.0) * 1000))
        return f"{pos.position_id}-rescue-buy-{tranche}"

    def _clear_rescue_buy_pending(self, pos: BracketPosition) -> None:
        pos.rescue_buy_pending_client_order_id = ""
        pos.rescue_buy_pending_shares = 0.0
        pos.rescue_buy_pending_price = 0.0

    def _update_post_fill_sell_readiness(self, pos: BracketPosition, now_ts: float) -> None:
        """Advance sell-readiness clocks for both bracket legs.

        For the runner profile, p1_sell_ready is set by _sell_with_balance_retry()
        on the first confirmed sell (or by actual spendable-balance discovery
        through the live sell path). The runner must not inherit the legacy 120s
        timer as a source of truth for sell readiness.
        """
        is_runner = self._runner_state_machine_enabled()

        if not pos.p1_sell_ready and pos.p1_filled_at > 0 and not is_runner:
            elapsed = now_ts - pos.p1_filled_at
            if elapsed >= self._SETTLEMENT_WINDOW_SECONDS:
                pos.p1_sell_ready = True
                pos.p1_sell_ready_secs = round(elapsed, 1)
                logger.info(
                    "BracketExecutor: ✅ settlement window elapsed — sells unblocked  "
                    "asset={}  leg=P1  secs={:.1f}  position_id={}",
                    pos.asset, elapsed, pos.position_id,
                )

        if not pos.p2_sell_ready and pos.p2_filled_at > 0:
            elapsed = now_ts - pos.p2_filled_at
            if elapsed >= self._SETTLEMENT_WINDOW_SECONDS:
                pos.p2_sell_ready = True
                pos.p2_sell_ready_secs = round(elapsed, 1)
                logger.info(
                    "BracketExecutor: ✅ settlement window elapsed — sells unblocked  "
                    "asset={}  leg=P2  secs={:.1f}  position_id={}",
                    pos.asset, elapsed, pos.position_id,
                )

    def _yes_remaining_shares(self, pos: BracketPosition) -> float:
        if pos.momentum_side == "YES":
            return max(float(pos.p1_shares or 0.0), 0.0)
        return max(float(pos.p2_remaining_shares or pos.p2_actual_filled_shares or 0.0), 0.0)

    def _no_remaining_shares(self, pos: BracketPosition) -> float:
        if pos.momentum_side == "NO":
            return max(float(pos.p1_shares or 0.0), 0.0)
        return max(float(pos.p2_remaining_shares or pos.p2_actual_filled_shares or 0.0), 0.0)

    def _leg_fill_price(self, pos: BracketPosition, side: str) -> float:
        if side == "YES":
            return (pos.p1_fill_price or pos.p1_price) if pos.momentum_side == "YES" else (pos.p2_fill_price or pos.p2_price)
        return (pos.p1_fill_price or pos.p1_price) if pos.momentum_side == "NO" else (pos.p2_fill_price or pos.p2_price)

    def _leg_token_id(self, pos: BracketPosition, side: str) -> str:
        if side == "YES":
            return pos.p1_token_id if pos.momentum_side == "YES" else pos.p2_token_id
        return pos.p1_token_id if pos.momentum_side == "NO" else pos.p2_token_id

    def _leg_sell_ready(self, pos: BracketPosition, side: str) -> bool:
        if side == "YES":
            return bool(pos.p1_sell_ready) if pos.momentum_side == "YES" else bool(pos.p2_sell_ready)
        return bool(pos.p1_sell_ready) if pos.momentum_side == "NO" else bool(pos.p2_sell_ready)

    def _set_leg_remaining_shares(self, pos: BracketPosition, side: str, shares: float) -> None:
        remaining = round(max(float(shares or 0.0), 0.0), 6)
        if side == "YES":
            if pos.momentum_side == "YES":
                pos.p1_shares = remaining
            else:
                pos.p2_remaining_shares = remaining
        else:
            if pos.momentum_side == "NO":
                pos.p1_shares = remaining
            else:
                pos.p2_remaining_shares = remaining

    def _post_bracket_outcome_pnls(self, pos: BracketPosition) -> tuple[float, float]:
        yes_shares = self._yes_remaining_shares(pos)
        no_shares = self._no_remaining_shares(pos)
        yes_fill = self._leg_fill_price(pos, "YES")
        no_fill = self._leg_fill_price(pos, "NO")
        yes_cost = yes_fill * (1.0 + taker_fee(yes_fill, category="crypto price"))
        no_cost = no_fill * (1.0 + taker_fee(no_fill, category="crypto price"))
        pnl_yes = float(pos.actual_pnl_usd or 0.0) + yes_shares * (1.0 - yes_cost) + no_shares * (-no_cost)
        pnl_no = float(pos.actual_pnl_usd or 0.0) + no_shares * (1.0 - no_cost) + yes_shares * (-yes_cost)
        return round(pnl_yes, 6), round(pnl_no, 6)

    async def _maybe_run_post_bracket_optimizer(
        self,
        pos: BracketPosition,
        *,
        yes_bid: float,
        no_bid: float,
        yes_ask: float,
        no_ask: float,
        asset_price: float,
    ) -> None:
        enabled = bool(getattr(self._cfg, "post_bracket_optimizer_enabled", False))
        log_only = bool(getattr(self._cfg, "post_bracket_optimizer_log_only", False))
        harvest_enabled = bool(getattr(self._cfg, "post_bracket_harvest_enabled", False))
        if not (enabled or log_only):
            return
        if pos.phase != BracketPhase.BRACKET_COMPLETE or pos.post_bracket_harvest_attempted:
            return

        max_time = float(getattr(self._cfg, "post_bracket_harvest_time_remaining_seconds", 0.0) or 0.0)
        if max_time <= 0:
            return
        now_ts = time.time()
        time_remaining = max(0.0, float(pos.window_close_ts) - now_ts)
        if time_remaining > max_time:
            return

        loser_bid_max = float(getattr(self._cfg, "post_bracket_harvest_loser_bid_max", 0.0) or 0.0)
        winner_ask_min = float(getattr(self._cfg, "post_bracket_harvest_winner_ask_min", 0.0) or 0.0)
        floor_target = float(getattr(self._cfg, "post_bracket_harvest_min_floor_target_usd", 0.0) or 0.0)
        min_margin_pct = float(getattr(self._cfg, "post_bracket_harvest_min_target_margin_pct", 0.0) or 0.0)
        min_sell_shares = float(getattr(self._cfg, "post_bracket_harvest_min_sell_shares", 1.0) or 1.0)
        max_sell_shares = float(getattr(self._cfg, "post_bracket_harvest_max_sell_shares", 1.0) or 1.0)

        yes_shares = self._yes_remaining_shares(pos)
        no_shares = self._no_remaining_shares(pos)
        yes_pnl, no_pnl = self._post_bracket_outcome_pnls(pos)
        floor_now = min(yes_pnl, no_pnl)

        yes_wins_now = asset_price >= float(pos.signal_asset_open or 0.0) if asset_price > 0 and pos.signal_asset_open > 0 else yes_ask >= no_ask
        if yes_wins_now:
            winner_side, winner_ask = "YES", yes_ask
            loser_side, loser_bid = "NO", no_bid
            loser_shares = no_shares
        else:
            winner_side, winner_ask = "NO", no_ask
            loser_side, loser_bid = "YES", yes_bid
            loser_shares = yes_shares

        margin_ok = True
        if min_margin_pct > 0 and asset_price > 0 and pos.signal_asset_open > 0:
            margin_pct = abs(asset_price - pos.signal_asset_open) / pos.signal_asset_open
            margin_ok = margin_pct >= min_margin_pct

        proceeds_per_share = loser_bid * (1.0 - taker_fee(loser_bid, category="crypto price")) if loser_bid > 0 else 0.0
        downside_per_share = max(0.0, 1.0 - proceeds_per_share)
        max_sell_by_floor = loser_shares
        if downside_per_share > 0:
            max_sell_by_floor = min(loser_shares, max(0.0, (floor_now - floor_target) / downside_per_share))

        reason = ""
        if loser_shares <= 0:
            reason = "NO_LOSER_SHARES"
        elif loser_bid <= 0:
            reason = "LOSER_BID_ZERO"
        elif loser_bid_max > 0 and loser_bid > loser_bid_max:
            reason = "LOSER_TOO_EXPENSIVE"
        elif winner_ask_min > 0 and winner_ask < winner_ask_min:
            reason = "WINNER_NOT_CLEAR"
        elif not margin_ok:
            reason = "TARGET_MARGIN_TOO_SMALL"
        elif not self._leg_sell_ready(pos, loser_side):
            reason = f"{loser_side}_NOT_SELL_READY"
        elif max_sell_by_floor < min_sell_shares:
            reason = "FLOOR_BUDGET_TOO_SMALL"

        self._audit({
            "type": "POST_BRACKET_EVAL",
            "position_id": pos.position_id,
            "asset": pos.asset,
            "time_remaining": round(time_remaining, 3),
            "winner_side": winner_side,
            "winner_ask": round(winner_ask, 4),
            "loser_side": loser_side,
            "loser_bid": round(loser_bid, 4),
            "loser_shares": round(loser_shares, 4),
            "floor_now": round(floor_now, 4),
            "floor_target": round(floor_target, 4),
            "max_sell_by_floor": round(max_sell_by_floor, 4),
            "max_sell_shares": round(max_sell_shares, 4),
            "harvest_enabled": harvest_enabled,
            "log_only": log_only,
            "reason": reason or "ELIGIBLE",
            "execution_mode": self.execution_mode,
            "ts": now_ts,
            "ts_iso": datetime.utcnow().isoformat() + "+00:00",
        })

        if reason:
            pos.post_bracket_harvest_attempted = True
            pos.post_bracket_harvest_action = reason
            return
        if log_only or not harvest_enabled:
            pos.post_bracket_harvest_attempted = True
            pos.post_bracket_harvest_action = "LOG_ONLY_ELIGIBLE"
            return

        capped_shares = loser_shares if max_sell_shares <= 0 else min(loser_shares, max_sell_shares)
        sell_shares = round(min(capped_shares, max_sell_by_floor), 6)
        sell_price = round(loser_bid, 2)
        token_id = self._leg_token_id(pos, loser_side)
        if sell_shares < min_sell_shares or not token_id:
            pos.post_bracket_harvest_attempted = True
            pos.post_bracket_harvest_action = "SELL_SIZE_OR_TOKEN_INVALID"
            return

        try:
            result = await self._client.place_sell_order(
                token_id=token_id,
                price=sell_price,
                size=sell_shares,
                entry_style="FOLLOW_TAKER",
                client_order_id=f"{pos.position_id}-post-bracket-{loser_side.lower()}",
            )
        except Exception as exc:
            pos.post_bracket_harvest_attempted = True
            pos.post_bracket_harvest_action = "SELL_FAILED"
            self._audit({
                "type": "POST_BRACKET_HARVEST_FAILED",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "loser_side": loser_side,
                "sell_price": sell_price,
                "sell_shares": sell_shares,
                "error": str(exc),
                "execution_mode": self.execution_mode,
                "ts": now_ts,
                "ts_iso": datetime.utcnow().isoformat() + "+00:00",
            })
            return

        status = str(result.get("status") or "").upper()
        fill_price = float(result.get("average_fill_price") or result.get("price") or sell_price or 0.0)
        fill_size = float(result.get("filled_size") or result.get("size") or 0.0)
        is_filled = fill_size > 0 and ("MATCHED" in status or "FILLED" in status)
        pos.post_bracket_harvest_attempted = True
        if not is_filled:
            pos.post_bracket_harvest_action = "SELL_NOT_FILLED"
            self._audit({
                "type": "POST_BRACKET_HARVEST_NOT_FILLED",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "loser_side": loser_side,
                "sell_price": sell_price,
                "sell_shares": sell_shares,
                "status": status,
                "execution_mode": self.execution_mode,
                "ts": now_ts,
                "ts_iso": datetime.utcnow().isoformat() + "+00:00",
            })
            return

        cost_basis = self._leg_fill_price(pos, loser_side) * (
            1.0 + taker_fee(self._leg_fill_price(pos, loser_side), category="crypto price")
        )
        proceeds = fill_price * (1.0 - taker_fee(fill_price, category="crypto price"))
        realized = round((proceeds - cost_basis) * fill_size, 4)
        new_remaining = max(0.0, loser_shares - fill_size)
        self._set_leg_remaining_shares(pos, loser_side, new_remaining)
        pos.actual_pnl_usd = round(float(pos.actual_pnl_usd or 0.0) + realized, 4)
        pos.post_bracket_harvest_action = f"SOLD_{loser_side}"

        self._audit({
            "type": "POST_BRACKET_HARVEST_FILLED",
            "position_id": pos.position_id,
            "asset": pos.asset,
            "winner_side": winner_side,
            "loser_side": loser_side,
            "sell_fill_price": round(fill_price, 4),
            "sell_fill_size": round(fill_size, 4),
            "realized_pnl": realized,
            "remaining_yes_shares": round(self._yes_remaining_shares(pos), 4),
            "remaining_no_shares": round(self._no_remaining_shares(pos), 4),
            "execution_mode": self.execution_mode,
            "ts": now_ts,
            "ts_iso": datetime.utcnow().isoformat() + "+00:00",
        })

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
        refresh_allowance: bool = True,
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
                    if p > 0.01 and p >= fallback_floor and p not in seen_prices:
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
                    refresh_allowance=refresh_allowance,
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
                err_text = str(exc)
                logger.warning(
                    "BracketExecutor: book sweep attempt failed  "
                    "asset={}  price={:.4f}  error={}  position_id={}",
                    asset, attempt_price, err_text, position_id,
                )
                if self._is_allowance_failure(err_text):
                    balance_match = self._RUNNER_BALANCE_RE.search(err_text)
                    if balance_match:
                        available = round(int(balance_match.group(1)) / 1_000_000, 6)
                        if available <= dust_shares:
                            logger.info(
                                "BracketExecutor: book sweep balance too small  "
                                "asset={}  available={:.6f}  position_id={}",
                                asset, available, position_id,
                            )
                            break
                        if available + 1e-9 < remaining:
                            remaining = round(available, 6)
                            attempt_idx = max(attempt_idx - 1, 0)
                            logger.info(
                                "BracketExecutor: book sweep balance adjust  "
                                "asset={}  requested={:.6f}  available={:.6f}  "
                                "retry_price={:.4f}  position_id={}",
                                asset, shares if total_filled <= 1e-9 else round(total_filled + remaining, 6),
                                available,
                                attempt_price,
                                position_id,
                            )
                            continue
                # On "no orders found" the snapshot price is already consumed —
                # re-fetch the book and rebuild remaining attempt prices from
                # the current top bid downward so we skip phantom levels.
                if self._is_fak_no_match_failure(err_text):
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

        # FOLLOW_TAKER_PARTIAL should get one bounded retry above the original
        # signal price so a one-tick lift in the live book does not kill the
        # smoke-test entry path. Keep the retry strictly inside the entry cap.
        if str(getattr(self._cfg, "phase1_entry_style", "") or "").upper() == "FOLLOW_TAKER_PARTIAL":
            chase_cents = float(getattr(self._cfg, "phase1_max_chase_cents", 0.0) or 0.0)
            if chase_cents > 0:
                return round(min(0.99, strategy_cap, initial_limit + chase_cents), 4)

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
        if (
            "fully filled or killed" in text
            or "couldn't be fully filled" in text
            or "no orders found to match with fak order" in text
        ):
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

    # Polygon ERC-1155 tokens take ~90-120s to credit after a FOK buy.
    # We block sell exits for this window and use the settlement hedge instead.
    # No API polling needed — purely time-based from pos.p1_filled_at.
    _SETTLEMENT_WINDOW_SECONDS: float = 120.0  # Reverted 180→120: tokens ARE credited at 120s (9c579abd p1_sell_ready=true confirmed). 180s only left 99s sell window on 5m contracts — worse.
    _AMBIGUOUS_PHASE1_RECONCILE_SECONDS: float = 8.0
    _AMBIGUOUS_PHASE1_RECONCILE_POLL_SECONDS: float = 1.0

    # Slippage buffer added to opposite_ask on hedge FOK orders so the order
    # fills even if the book moves slightly between tick and API arrival.
    _HEDGE_SLIPPAGE_BUFFER: float = 0.02

    async def _reconcile_ambiguous_phase1_submission(
        self,
        *,
        token_id: str,
        market_id: str,
        client_order_id: str,
        min_shares: float,
        fallback_price: float,
        timeout_seconds: float | None = None,
        poll_seconds: float | None = None,
    ) -> dict[str, Any] | None:
        timeout = max(
            float(
                self._AMBIGUOUS_PHASE1_RECONCILE_SECONDS
                if timeout_seconds is None
                else timeout_seconds
            ),
            0.0,
        )
        poll = max(
            float(
                self._AMBIGUOUS_PHASE1_RECONCILE_POLL_SECONDS
                if poll_seconds is None
                else poll_seconds
            ),
            0.0,
        )
        deadline = time.monotonic() + timeout
        max_polls = 0
        if poll > 0:
            max_polls = max(int(timeout / poll), 0) + 1
        poll_count = 0

        while True:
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

            if time.monotonic() >= deadline or poll <= 0 or poll_count >= max_polls:
                break
            poll_count += 1
            await asyncio.sleep(poll)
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

    def _check_entry_filter(
        self,
        event: BracketSignalEvent,
        *,
        force_eval: bool = False,
    ) -> tuple[bool, str]:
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
        if not force_eval and not bool(getattr(self._cfg, "entry_filter_enabled", False)):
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

        # 4. EMA trend filter — block entries where 30s BTC trend contradicts signal
        # YES signal + BTC falling in last 30s = lag model wrong direction → skip
        # NO signal + BTC rising in last 30s = lag model wrong direction → skip
        if bool(getattr(self._cfg, "entry_filter_check_ema_trend", True)):
            ema_trend = getattr(event, "btc_ema_trend", "NEUTRAL")
            if ema_trend != "NEUTRAL":
                contradicts = (
                    (event.momentum_side == "YES" and ema_trend == "DOWN")
                    or (event.momentum_side == "NO"  and ema_trend == "UP")
                )
                if contradicts:
                    ema_pct = getattr(event, "btc_ema_trend_pct", 0.0)
                    return True, f"EMA_CONTRA:{event.momentum_side}_vs_{ema_trend}({ema_pct*100:.3f}%)"

        # 5. Minimum confidence score gate
        # Data (Mar 25 full day, 47 trades): conf=5 → -$3.15 net, conf≥6 → +$6.40 net.
        # Set entry_filter_min_confidence_score: 0 in config to disable.
        _min_conf = int(getattr(self._cfg, "entry_filter_min_confidence_score", 0))
        if _min_conf > 0:
            _sig_conf = int(getattr(event, "confidence_score", 5))
            if _sig_conf < _min_conf:
                return True, f"LOW_CONFIDENCE:{_sig_conf}<{_min_conf}"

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
        if entries_so_far <= 0:
            entries_so_far = self._rebuild_window_entry_count(
                event.asset,
                event.window_open_ts,
            )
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

        # ── Entry filter shadow: record what would have happened ─────────
        if bool(getattr(self._cfg, "entry_filter_shadow_logging_enabled", False)):
            shadow_skip, shadow_reason = self._check_entry_filter(event, force_eval=True)
            logger.info(
                "BracketExecutor: entry filter shadow  asset={}  would_skip={}  reason={}  "
                "model={}  mp={:.4f}  opp={:.4f}  mins={:.1f}",
                event.asset,
                shadow_skip,
                shadow_reason if shadow_skip else "PASS",
                event.entry_model,
                event.momentum_price,
                event.opposite_price,
                event.minutes_remaining,
            )
            self._audit({
                "type": "SIGNAL_FILTER_SHADOW",
                "asset": event.asset,
                "event_id": event.event_id,
                "would_skip": shadow_skip,
                "reason": shadow_reason if shadow_skip else "PASS",
                "filter_enabled": bool(getattr(self._cfg, "entry_filter_enabled", False)),
                "entry_model": event.entry_model,
                "momentum_price": round(event.momentum_price, 4),
                "opposite_price": round(event.opposite_price, 4),
                "minutes_remaining": round(event.minutes_remaining, 2),
                "chop_score": round(float(getattr(event, "chop_score", 0.0) or 0.0), 3),
                "lag_gap": round(float(getattr(event, "lag_gap", 0.0) or 0.0), 4),
                "confidence_score": int(getattr(event, "confidence_score", 5) or 5),
                "btc_ema_trend": str(getattr(event, "btc_ema_trend", "NEUTRAL") or "NEUTRAL"),
                "btc_ema_trend_pct": round(float(getattr(event, "btc_ema_trend_pct", 0.0) or 0.0), 6),
            })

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
        # Apply confidence-tiered sizing if configured
        _conf_score = int(getattr(event, "confidence_score", 5))
        _conf_low_max  = int(getattr(self._cfg, "confidence_tier_low_max", 4))
        _conf_high_min = int(getattr(self._cfg, "confidence_tier_high_min", 8))
        _base_shares = float(self._cfg.phase1_shares)
        if _conf_score <= _conf_low_max:
            _base_shares = float(getattr(self._cfg, "confidence_shares_low", _base_shares))
        elif _conf_score >= _conf_high_min:
            _base_shares = float(getattr(self._cfg, "confidence_shares_high", _base_shares))
        else:
            _base_shares = float(getattr(self._cfg, "confidence_shares_mid", _base_shares))
        # ── Overnight chop guard [C] ────────────────────────────────────────
        # Cap shares during high-whipsaw overnight window (default midnight–6am ET).
        # Data: Mar 23 23:00 = -$10.49 (0W/7L), Mar 24 01:00 = -$5.47 (4W/8L).
        # All losses were rescue whipsaws in choppy low-liquidity conditions.
        _overnight_enabled = bool(getattr(self._cfg, "overnight_chop_guard_enabled", False))
        if _overnight_enabled:
            _et_offset_hours = -4  # EDT (UTC-4); bot handles DST implicitly via fixed offset
            _now_et_hour = (datetime.now(timezone.utc).hour + _et_offset_hours) % 24
            _night_start = int(getattr(self._cfg, "overnight_chop_start_hour_et", 0))
            _night_end   = int(getattr(self._cfg, "overnight_chop_end_hour_et", 6))
            _night_cap   = float(getattr(self._cfg, "overnight_chop_max_shares", 5.0))
            # Handle wrap-around (e.g. 22:00–04:00) — current window is 0–6 so no wrap needed
            _in_overnight = _night_start <= _now_et_hour < _night_end
            if _in_overnight and _base_shares > _night_cap:
                logger.info(
                    "BracketExecutor: 🌙 Overnight chop guard active ({}:xx ET) — "
                    "capping shares {:.0f} → {:.0f}",
                    _now_et_hour, _base_shares, _night_cap,
                )
                _base_shares = _night_cap
        # ── Hard live share cap (go-live safety ceiling) ────────────────────
        # Applied last, after confidence tier and overnight guard.
        # Prevents the untested conf=8-10 (15-share) tier from firing in live
        # trading before it has been validated. Set live_max_shares_cap: 0 to
        # remove the cap once conf=8-10 signals have been observed in live mode.
        _live_cap = float(getattr(self._cfg, "live_max_shares_cap", 0.0))
        if _live_cap > 0 and _base_shares > _live_cap:
            logger.info(
                "BracketExecutor: 🔒 Live share cap active — capping shares "
                "{:.0f} → {:.0f}  position_id will be assigned",
                _base_shares, _live_cap,
            )
            _base_shares = _live_cap
        # ────────────────────────────────────────────────────────────────────
        primary_target_shares = max(
            round(_base_shares, 3),
            self._cfg.min_bracket_shares,
        )
        min_shares = max(round(self._cfg.min_bracket_shares, 3), 0.001)
        liquidity_fallback_shares = self._phase1_liquidity_fallback_size(
            primary_target_shares,
            float(getattr(self._cfg, "phase1_liquidity_fallback_shares", 0.0) or 0.0),
            min_shares,
        )
        size_plan = [primary_target_shares]
        if liquidity_fallback_shares > 0:
            size_plan.append(liquidity_fallback_shares)
        target_shares = primary_target_shares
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
        phase1_filled = entry_style not in {"FOLLOW_TAKER", "FOLLOW_TAKER_PARTIAL"}

        for size_plan_index, planned_target_shares in enumerate(size_plan):
            target_shares = planned_target_shares
            shares = target_shares
            using_liquidity_fallback = size_plan_index > 0
            fallback_armed = False
            if using_liquidity_fallback:
                logger.info(
                    "BracketExecutor: Phase 1 liquidity fallback active  asset={} position_id={} "
                    "primary_shares={:.3f} fallback_shares={:.3f}",
                    event.asset,
                    position_id,
                    primary_target_shares,
                    target_shares,
                )

            for attempt_index in range(retry_budget + 1):
                attempt_price = entry_price if attempt_index == 0 else retry_ceiling_price

                # FOLLOW_TAKER_PARTIAL should trust the exchange on entry: submit the
                # bounded FAK immediately instead of letting one local orderbook
                # snapshot veto the trade. For pure FOLLOW_TAKER/FOK, keep the older
                # optional first-attempt skip only.
                skip_depth_precheck = (
                    entry_style == "FOLLOW_TAKER_PARTIAL"
                    or (
                        attempt_index == 0
                        and entry_style == "FOLLOW_TAKER"
                        and bool(getattr(self._cfg, "phase1_skip_depth_precheck", False))
                    )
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
                    if attempt_index > 0 and entry_style == "FOLLOW_TAKER":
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
                                "target_shares": target_shares,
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
                                "target_shares": target_shares,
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
                        if (
                            not using_liquidity_fallback
                            and liquidity_fallback_shares > 0
                            and self._should_trigger_phase1_liquidity_fallback(status="DEPTH_TOO_THIN")
                        ):
                            fallback_armed = True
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
                        entry_style in {"FOLLOW_TAKER", "FOLLOW_TAKER_PARTIAL"}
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
                                "target_shares": target_shares,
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
                                "target_shares": target_shares,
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
                                        "target_shares": target_shares,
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
                                        "target_shares": target_shares,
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
                        if (
                            not using_liquidity_fallback
                            and liquidity_fallback_shares > 0
                            and self._should_trigger_phase1_liquidity_fallback(error=error_text)
                        ):
                            fallback_armed = True
                            break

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
                if entry_style in {"FOLLOW_TAKER", "FOLLOW_TAKER_PARTIAL"}:
                    filled, fill_price, fill_payload = await self._confirm_follow_taker_fill(
                        order_result=result,
                        order_id=order_id,
                        expected_size=shares,
                        fallback_price=attempt_price,
                        allow_partial=entry_style == "FOLLOW_TAKER_PARTIAL",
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
                                "target_shares": target_shares,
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
                        if (
                            not using_liquidity_fallback
                            and liquidity_fallback_shares > 0
                            and self._should_trigger_phase1_liquidity_fallback(
                                status=attempt_status,
                                error=str(fill_payload.get("error") or ""),
                            )
                        ):
                            fallback_armed = True
                            break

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
                            "signal_lag_gap": round(float(getattr(event, "lag_gap", 0.0) or 0.0), 6),
                            "signal_chop_score": round(float(getattr(event, "chop_score", 0.0) or 0.0), 4),
                            "signal_asset_move_pct": round(float(getattr(event, "asset_move_pct", 0.0) or 0.0) * 100, 5),
                            "signal_minutes_remaining": round(float(event.minutes_remaining or 0.0), 2),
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
                    # Use the actual fill size reported by the exchange. On
                    # Polymarket, price improvement can increase the credited share
                    # count above the nominal request, so entry fills must never be
                    # capped back down to the requested size.
                    actual_fill_size = self._reported_filled_size(
                        fill_payload,
                        shares,
                        cap_to_fallback=entry_style != "FOLLOW_TAKER_PARTIAL",
                    )
                    if actual_fill_size > 1e-6:
                        shares = actual_fill_size
                    break
                break

            if phase1_filled:
                break
            if fallback_armed:
                logger.info(
                    "BracketExecutor: Phase 1 switching to liquidity fallback size  asset={} "
                    "position_id={} primary_shares={:.3f} fallback_shares={:.3f}",
                    event.asset,
                    position_id,
                    primary_target_shares,
                    liquidity_fallback_shares,
                )
                result = None
                order_id = ""
                fill_payload = {}
                fill_price = 0.0
                continue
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
                "signal_lag_gap": round(float(getattr(event, "lag_gap", 0.0) or 0.0), 6),
                "signal_chop_score": round(float(getattr(event, "chop_score", 0.0) or 0.0), 4),
                "signal_asset_move_pct": round(float(getattr(event, "asset_move_pct", 0.0) or 0.0) * 100, 5),
                "signal_minutes_remaining": round(float(event.minutes_remaining or 0.0), 2),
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
            signal_lag_gap=round(float(getattr(event, "lag_gap", 0.0) or 0.0), 6),
            signal_chop_score=round(float(getattr(event, "chop_score", 0.0) or 0.0), 4),
            signal_asset_move_pct=round(float(getattr(event, "asset_move_pct", 0.0) or 0.0), 6),
            signal_asset_open=round(float(getattr(event, "asset_open", 0.0) or 0.0), 6),
            signal_asset_current=round(float(getattr(event, "asset_current", 0.0) or 0.0), 6),
            signal_opposite_price=round(float(getattr(event, "opposite_price", 0.0) or 0.0), 4),
            signal_momentum_ask_size=round(float(getattr(event, "momentum_ask_size", 0.0) or 0.0), 2),
            signal_implied_price=round(float(getattr(event, "implied_momentum_price", 0.0) or 0.0), 6),
            confidence_score=int(getattr(event, "confidence_score", 5)),
        )
        self._filter_stats["EXECUTED"] = self._filter_stats.get("EXECUTED", 0) + 1

        if entry_style in {"FOLLOW_TAKER", "FOLLOW_TAKER_PARTIAL"}:
            pos.phase = BracketPhase.PHASE1_FILLED
            pos.p1_fill_price = fill_price
            pos.p1_filled_at = time.time()
            pos.p1_notional_usd = round(pos.p1_fill_price * shares, 4)
            # p1_sell_ready is set by time elapsed in tick() — no API polling needed
            logger.info(
                "BracketExecutor: Phase 1 FILLED ({})  "
                "asset={}  fill_price={:.4f}  signal_price={:.4f} "
                "submit_limit={:.4f} shares={:.3f}  position_id={}",
                entry_style,
                event.asset,
                pos.p1_fill_price,
                signal_price,
                entry_price,
                shares,
                position_id,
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
                "style": entry_style,
                "execution_mode": self.execution_mode,
                "attempt_log": attempt_log,
                # ── Signal quality at entry (for post-run calibration) ──────
                "signal_lag_gap": pos.signal_lag_gap,
                "signal_chop_score": pos.signal_chop_score,
                "signal_asset_move_pct": round(pos.signal_asset_move_pct * 100, 5),
                "signal_opposite_price": pos.signal_opposite_price,
                "signal_momentum_ask_size": pos.signal_momentum_ask_size,
                "signal_implied_price": pos.signal_implied_price,
                "signal_minutes_remaining": pos.signal_minutes_remaining,
                "confidence_score": pos.confidence_score,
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
            "confidence_score": int(getattr(event, "confidence_score", 5)),
        })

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
        asset_price: float = 0.0,
    ) -> None:
        """
        Called every poll cycle (~1 s) per asset.

          PHASE1_PENDING → poll CLOB for fill (PASSIVE_LIMIT only)
          PHASE1_FILLED  → check hard exit first, then Phase 2 if still open

        asset_price: live BTC/ETH spot price (from Binance WebSocket via watcher).
          When non-zero, it is appended to pos.btc_tick_buffer so that
          _btc_consecutive_adverse_ticks() can detect early reversal signals
          before Polymarket reprices.
        """
        for pos in list(self._positions.values()):
            if pos.asset != asset:
                continue
            if pos.phase == BracketPhase.PHASE1_PENDING:
                await self._poll_phase1_fill(pos)
            elif pos.phase == BracketPhase.PHASE1_FILLED:
                # ── Append BTC spot price to tick buffer ──────────────────────
                # Only capture when we have a live price (non-zero).  The deque
                # is bounded at maxlen=50 so it never grows unboundedly.
                if asset_price > 0:
                    pos.btc_tick_buffer.append((time.time(), asset_price))

                # Time-based settlement window: no API polling.
                # Sells are blocked for _SETTLEMENT_WINDOW_SECONDS after fill;
                # the settlement hedge fires instead during that window.
                self._update_post_fill_sell_readiness(pos, time.time())

                # Update running peak of momentum-side ask since fill.
                _momentum_ask = yes_ask if pos.momentum_side == "YES" else no_ask
                if _momentum_ask > 0 and _momentum_ask > pos.peak_momentum_price:
                    pos.peak_momentum_price = _momentum_ask

                if pos.rescue_sell_pending_order_id:
                    rescue_pending = await self._poll_rescue_sell_pending(pos)
                    if pos.phase != BracketPhase.PHASE1_FILLED or rescue_pending:
                        continue
                if pos.rescue_buy_pending_client_order_id:
                    rescue_buy_pending = await self._poll_rescue_buy_pending(pos)
                    if pos.phase != BracketPhase.PHASE1_FILLED or rescue_buy_pending:
                        continue

                # Layer 0: Settlement hedge — during token settlement window, buy
                # opposite side instead of selling (tokens not yet credited to wallet).
                # Skipped for runner profile: runner always prefers sell-retry over bracket.
                _is_runner = float(getattr(self._cfg, "runner_proof_threshold_cents", 0.0) or 0.0) > 0
                if not _is_runner:
                    await self._check_settlement_hedge(pos, yes_ask, no_ask)
                    if pos.phase != BracketPhase.PHASE1_FILLED:
                        continue  # hedge fired → BRACKET_COMPLETE, skip all exit layers

                # Phase 0 early-failure hedge — defend obvious early losers
                # before they drift into the late rescue disaster zone.
                await self._check_phase0_early_hedge(
                    pos,
                    yes_ask,
                    no_ask,
                    yes_bid=yes_bid,
                    no_bid=no_bid,
                )
                if pos.phase != BracketPhase.PHASE1_FILLED:
                    continue

                # Runner proof-line state machine — runs FIRST, before rescue and hard exit.
                # Gated by runner_proof_threshold_cents > 0 (safe default = 0 = disabled).
                # Handles pre-proof defense, proof-loss SOS, and hard floor SOS.
                if float(getattr(self._cfg, "runner_proof_threshold_cents", 0.0) or 0.0) > 0:
                    await self._check_runner_state_machine(
                        pos, yes_bid, no_bid, yes_ask, no_ask
                    )
                    if pos.phase != BracketPhase.PHASE1_FILLED:
                        continue
                    if pos.stop_loss_resting_order_id:
                        continue

                # Phase 2 markers (non-runner profiles only). For runner, _update_phase2_markers
                # returns immediately when runner_phase2_markers_enabled=False.
                if (
                    not bool(getattr(self._cfg, "phase2_harvest_enabled", True))
                    and pos.phase == BracketPhase.PHASE1_FILLED
                    and not pos.hard_exit_reason
                    and not pos.early_exit_partial_reason
                ):
                    await self._update_phase2_markers(pos, yes_ask, no_ask, yes_bid=yes_bid, no_bid=no_bid)

                # Rescue bracket — fires when momentum side falls rescue_trigger_drop_cents
                # below entry.  Smart exit: sells YES tokens when p1_sell_ready (saves
                # ~30-50% vs buy-NO via spread math), otherwise buys opposite with USDC.
                await self._check_rescue_bracket(pos, yes_ask, no_ask, yes_bid=yes_bid, no_bid=no_bid)
                if pos.phase != BracketPhase.PHASE1_FILLED:
                    continue  # rescue complete → BRACKET_COMPLETE

                # Safe-y emergency rescue — narrow gap: safe_y reached within 120s
                # but position collapses violently before sells unlock.
                await self._check_safe_y_emergency_rescue(pos, yes_ask, no_ask, yes_bid=yes_bid, no_bid=no_bid)
                if pos.phase != BracketPhase.PHASE1_FILLED:
                    continue

                # Phase 2 harvest (profit locking): safe_y / ideal_y — only when rescue NOT active.
                # Once rescue fires, the downside is bracketed; Phase 2 is redundant.
                # For the runner profile _execute_phase2_harvest returns immediately
                # (phase2_harvest_enabled=False); for the old profile it delegates to
                # _check_phase2 which handles its own marker tracking as before.
                if (
                    not pos.rescue_triggered
                    and pos.phase == BracketPhase.PHASE1_FILLED
                    and self._cfg.phase2_enabled
                    and not pos.hard_exit_reason
                    and not pos.early_exit_partial_reason
                ):
                    await self._execute_phase2_harvest(pos, yes_ask, no_ask, yes_bid=yes_bid, no_bid=no_bid)
                    if pos.phase != BracketPhase.PHASE1_FILLED:
                        continue

                if not pos.rescue_triggered:
                    # Layer 0.5: Runner profit-lock — Phase 2 never armed, but the
                    # trade already made a strong move in our favour and is now
                    # giving back a meaningful chunk of that run.
                    await self._check_runner_profit_lock(pos, yes_ask, no_ask, yes_bid=yes_bid, no_bid=no_bid)
                    if pos.phase != BracketPhase.PHASE1_FILLED:
                        continue

                    # Layer 1: Shallow reversal sell — armed but never tightened, price
                    # reversed from peak.  Fires before hard exit (at a better price).
                    await self._check_shallow_reversal_sell(pos, yes_ask, no_ask, yes_bid=yes_bid, no_bid=no_bid)
                    if pos.phase != BracketPhase.PHASE1_FILLED:
                        continue

                    # Layer 2: Reversal exit — armed (safe_y or ideal_y confirmed), momentum
                    # crosses back below the armed threshold.  Catches tightened positions
                    # (which Layer 1 skips) and fires earlier than the 0.50 hard exit floor.
                    await self._check_reversal_exit(pos, yes_ask, no_ask, yes_bid=yes_bid, no_bid=no_bid)
                    if pos.phase != BracketPhase.PHASE1_FILLED:
                        continue

                    # Layer 3: Pre-arm crossback stop — never armed, price drifted below
                    # entry by the configured buffer.  Cuts loss before hard-exit level.
                    await self._check_crossback_stop(pos, yes_ask, no_ask, yes_bid=yes_bid, no_bid=no_bid)
                    if pos.phase != BracketPhase.PHASE1_FILLED:
                        continue

                    # Layer 4a: Resting stop-loss sell (GTC) — post at stop price and
                    # wait for a buyer; cancel if price recovers.  Only active when
                    # stop_loss_resting_enabled=True.  Poll existing resting order first.
                    if bool(getattr(self._cfg, "stop_loss_resting_enabled", False)):
                        await self._poll_stop_loss_resting(pos)
                        if pos.phase != BracketPhase.PHASE1_FILLED:
                            continue
                        await self._check_stop_loss_resting(
                            pos, yes_bid=yes_bid, no_bid=no_bid, yes_ask=yes_ask, no_ask=no_ask
                        )
                        if pos.phase != BracketPhase.PHASE1_FILLED:
                            continue
                    else:
                        # Layer 4b: Hard exit — last-resort stop (50c or final window).
                        # Suppressed while rescue is active — rescue buys NO instead of selling YES.
                        await self._check_hard_exit(pos, yes_ask, no_ask, yes_bid=yes_bid, no_bid=no_bid)

            elif pos.phase == BracketPhase.PHASE2_PENDING and pos.p2_resting_order_id:
                # Resting Phase 2 order is live: poll fill status each tick.
                await self._poll_phase2_resting_order(pos)
                if pos.phase == BracketPhase.PHASE2_PENDING:
                    # Reversal exit: if momentum drops back below the armed threshold,
                    # cancel the resting P2 and sell P1 while liquidity exists.
                    # This prevents "zombie" positions where hard exit fires 20-40 times
                    # on a dry book after a violent reversal.
                    await self._check_reversal_exit(pos, yes_ask, no_ask, yes_bid=yes_bid, no_bid=no_bid)
                if pos.phase == BracketPhase.PHASE2_PENDING:
                    # Still pending — also check hard exit (stop hit cancels P2 and
                    # falls through to a normal Phase 1 sell).
                    await self._check_hard_exit(pos, yes_ask, no_ask, yes_bid=yes_bid, no_bid=no_bid)
            elif pos.phase == BracketPhase.BRACKET_COMPLETE:
                self._update_post_fill_sell_readiness(pos, time.time())
                await self._maybe_run_post_bracket_optimizer(
                    pos,
                    yes_bid=yes_bid,
                    no_bid=no_bid,
                    yes_ask=yes_ask,
                    no_ask=no_ask,
                    asset_price=asset_price,
                )

    # ── Hard exit — cut losses mid-window ────────────────────────────────

    # ── Layer 0: Settlement hedge ─────────────────────────────────────────

    async def _check_settlement_hedge(
        self,
        pos: BracketPosition,
        yes_ask: float,
        no_ask: float,
        *,
        stop_triggered: bool = False,
    ) -> None:
        """
        During the Polygon token settlement window (~90-120s after FOK buy),
        conditional tokens are not yet credited to the wallet and ALL sell
        orders fail with "not enough balance / allowance".

        Instead of trying to sell (which always fails), buy the OPPOSITE side
        using USDC (always available — no settlement delay). This creates a
        delta-neutral bracket:

          At settlement, exactly one side pays $1/share, the other $0.
          Guaranteed PnL per share = 1.00 − entry_price − hedge_price
          (negative = locked loss, but fully predictable and capped)

        Example: entry NO @ 0.60, hedge YES @ 0.50 → loss = 0.10/share
        vs. riding to 1¢ settlement → loss = 0.59/share

        Fires only when:
          • p1_sell_ready = False (settlement window still active)
          • momentum_ask has fallen by crossback_stop_buffer from entry
          • opposite_ask × shares ≥ $1.00 (Polymarket minimum notional)
            — clears automatically when opposite side rises to ~$0.50+
        """
        if self._runner_state_machine_enabled():
            return
        if pos.phase != BracketPhase.PHASE1_FILLED:
            return
        # Explicit kill switch — data shows hedge is net destructive (-$23.27 over 11 hedges)
        # when fired speculatively on all positions during the lock window.
        # EXCEPTION: when stop_triggered=True, STOP_50C already confirmed we are losing —
        # buying the opposite caps a known loss instead of hedging a potential winner.
        if not stop_triggered and not bool(getattr(self._cfg, "settlement_hedge_enabled", True)):
            return
        if pos.p1_sell_ready:
            return  # settlement window elapsed — normal sell exits are active
        if pos.settlement_hedge_triggered:
            return  # already hedged this position
        if pos.hard_exit_reason or pos.early_exit_partial_reason:
            return

        # 2-second retry cooldown — faster retries during fast crashes so
        # the FOK re-submits while the opposite side is still cheap.
        hedge_cooldown = 2.0
        now_ts = time.time()
        if (
            pos.settlement_hedge_last_attempt_ts > 0
            and (now_ts - pos.settlement_hedge_last_attempt_ts) < hedge_cooldown
        ):
            return

        momentum_ask = yes_ask if pos.momentum_side == "YES" else no_ask
        opposite_ask = no_ask  if pos.momentum_side == "YES" else yes_ask
        opposite_token_id = pos.p2_token_id

        if momentum_ask <= 0 or opposite_ask <= 0 or not opposite_token_id:
            return

        entry  = pos.p1_fill_price or pos.p1_price
        buffer = float(getattr(self._cfg, "crossback_stop_buffer", 0.04) or 0.04)

        # Trigger: fixed drop from entry only.
        # Removed trailing stop from peak — data shows it fired EARLIER than
        # the base buffer whenever price briefly peaked then reversed, causing
        # hedges on correct-direction signals. ALL 6 settled hedge losses were
        # on positions that ultimately won. Plain fixed buffer is more conservative.
        # EXCEPTION: stop_triggered=True means STOP_50C already confirmed price ≤ 0.50
        # — skip the buffer check, we are already past the stop level.
        _trigger = entry - buffer

        if not stop_triggered and momentum_ask > _trigger:
            return  # not far enough against us yet

        shares = pos.p1_shares
        min_notional = float(getattr(self._cfg, "min_order_notional_usd", 1.0) or 1.0)
        notional = round(shares * opposite_ask, 4)

        if notional < min_notional:
            # Opposite side hasn't risen enough yet — retry each tick until it does.
            # (Happens on slow declines; fast crashes clear this immediately.)
            logger.debug(
                "BracketExecutor: settlement hedge waiting for opposite side to rise  "
                "asset={}  opposite_ask={:.4f}  notional={:.4f}  min={:.2f}  position_id={}",
                pos.asset, opposite_ask, notional, min_notional, pos.position_id,
            )
            return

        # Fire immediately at current opposite ask — no waiting.
        # When momentum crashes (e.g. NO 0.59→0.40), the opposite (YES) rises
        # (0.41→0.60), moving AWAY from break-even. Waiting for break-even is
        # impossible in a crash and just exposes us to full binary loss.
        # Add a 2-cent slippage buffer so the FOK lands even if the ask moves
        # slightly between tick and API arrival.
        break_even_price = round(1.0 - entry, 2)
        target_price     = min(round(opposite_ask + self._HEDGE_SLIPPAGE_BUFFER, 2), 0.99)
        locked_loss_est  = round((entry + target_price - 1.0) * shares, 4)
        stage            = "BREAK_EVEN" if opposite_ask <= break_even_price else "ASK_FOK"

        logger.info(
            "BracketExecutor: 🛡 Settlement hedge firing [{}]  asset={}  "
            "entry={:.4f}  momentum_now={:.4f}  opposite_ask={:.4f}  "
            "target={:.4f}  break_even={:.4f}  shares={:.2f}  "
            "est_locked_loss=${:.4f}  position_id={}",
            stage, pos.asset, entry, momentum_ask, opposite_ask,
            target_price, break_even_price, shares, locked_loss_est, pos.position_id,
        )

        pos.settlement_hedge_last_attempt_ts = now_ts

        try:
            result = await self._client.place_buy_order(
                token_id=opposite_token_id,
                price=target_price,
                size=shares,
                entry_style="FOLLOW_TAKER",
            )
        except Exception as exc:
            logger.warning(
                "BracketExecutor: settlement hedge order failed  asset={}  "
                "target_price={:.4f}  stage={}  error={}  position_id={}",
                pos.asset, target_price, stage, exc, pos.position_id,
            )
            self._audit({
                "type": "SETTLEMENT_HEDGE_FAILED",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "entry_price": entry,
                "momentum_ask": momentum_ask,
                "target_price": target_price,
                "break_even_price": break_even_price,
                "stage": stage,
                "shares": shares,
                "error": str(exc),
                "execution_mode": self.execution_mode,
                "ts": now_ts,
                "ts_iso": datetime.utcnow().isoformat() + "+00:00",
            })
            return

        fill_price = float(
            result.get("average_fill_price")
            or result.get("price")
            or target_price
        )
        fill_size  = float(result.get("filled_size") or result.get("size") or 0.0)
        status     = str(result.get("status") or "").upper()
        _is_filled_status = ("MATCHED" in status or "FILLED" in status)

        # CRITICAL: MATCHED/FILLED with missing fill_size → infer full fill, never retry
        if _is_filled_status and fill_size < 1e-6:
            logger.warning(
                "BracketExecutor: settlement hedge MATCHED but fill_size=0 — "
                "inferring full fill  shares={:.2f}  position_id={}",
                shares, pos.position_id,
            )
            fill_size = shares

        if not _is_filled_status:
            logger.warning(
                "BracketExecutor: settlement hedge FOK not filled — will retry  "
                "asset={}  status={}  target_price={:.4f}  stage={}  position_id={}",
                pos.asset, status, target_price, stage, pos.position_id,
            )
            self._audit({
                "type": "SETTLEMENT_HEDGE_NOT_FILLED",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "status": status,
                "target_price": target_price,
                "break_even_price": break_even_price,
                "stage": stage,
                "shares": shares,
                "execution_mode": self.execution_mode,
                "ts": now_ts,
                "ts_iso": datetime.utcnow().isoformat() + "+00:00",
            })
            return

        # ── Hedge filled — lock the bracket ───────────────────────────────
        pos.settlement_hedge_triggered     = True
        pos.settlement_hedge_fill_price    = fill_price
        pos.settlement_hedge_filled_shares = fill_size

        # Wire into Phase 2 fields so on_window_close BRACKET_COMPLETE
        # settlement logic calculates PnL correctly (no code changes needed there).
        pos.p2_fill_price           = fill_price
        pos.p2_actual_filled_shares = fill_size
        pos.p2_remaining_shares     = fill_size
        pos.p2_shares               = fill_size
        pos.p2_filled_at            = now_ts
        pos.p2_sell_ready           = False
        pos.phase                   = BracketPhase.BRACKET_COMPLETE

        locked_loss = round((entry + fill_price - 1.0) * min(shares, fill_size), 4)

        logger.info(
            "BracketExecutor: ✅ SETTLEMENT HEDGE LOCKED [{}]  asset={}  "
            "entry={:.4f}  hedge={:.4f}  break_even={:.4f}  shares={:.2f}  "
            "locked_loss=${:.4f}  (vs full loss ~${:.4f})  position_id={}",
            stage, pos.asset, entry, fill_price, break_even_price, fill_size,
            locked_loss, round(entry * shares, 4), pos.position_id,
        )
        self._audit({
            "type": "SETTLEMENT_HEDGE_FILLED",
            "position_id": pos.position_id,
            "asset": pos.asset,
            "momentum_side": pos.momentum_side,
            "entry_price": entry,
            "break_even_price": break_even_price,
            "stage": stage,
            "hedge_fill_price": fill_price,
            "hedge_shares": fill_size,
            "momentum_ask_at_trigger": momentum_ask,
            "locked_loss_usd": locked_loss,
            "full_loss_avoided_usd": round(entry * shares - locked_loss, 4),
            "seconds_since_fill": round(now_ts - (pos.p1_filled_at or pos.opened_at), 1),
            "execution_mode": self.execution_mode,
            "ts": now_ts,
            "ts_iso": datetime.utcnow().isoformat() + "+00:00",
        })

    # ── BTC tick-lead helpers ───────────────────────────────────────────────

    def _btc_consecutive_adverse_ticks(
        self,
        pos: "BracketPosition",
        n_required: int = 3,
        min_move_pct: float = 0.0001,
    ) -> int:
        """
        Count the number of *consecutive* adverse BTC ticks at the tail of
        pos.btc_tick_buffer.

        "Adverse" means the BTC price is moving AGAINST the momentum_side trade:
          • momentum_side == "YES" (we bet BTC goes UP)  → adverse = DOWN ticks
          • momentum_side == "NO"  (we bet BTC goes DOWN) → adverse = UP ticks

        A tick is considered adverse if it moved by at least min_move_pct from
        the previous tick in the adverse direction.  A tick that barely moves
        (< min_move_pct) is treated as neutral and breaks the adverse streak.

        Returns:
          int — number of consecutive adverse ticks at the END of the buffer.
                Returns 0 if buffer has < 2 entries.
                Returns n_required (or more) when the signal threshold is met.

        Design notes:
          • Uses only the tail of the buffer — older ticks are irrelevant.
          • min_move_pct default (0.01%) filters Binance rounding noise.
            At BTC = $85 000, 0.01% = $8.50 per tick — a genuine directional move.
          • Called from _check_rescue_bracket (BTC early trigger) and _check_phase2
            (BTC reversal trigger).  Both use the same buffer to avoid duplicating
            tick storage.
        """
        buf = pos.btc_tick_buffer
        if len(buf) < 2:
            return 0

        # Determine adverse direction for this position.
        # YES trade: we profit if BTC goes up → adverse = BTC going DOWN
        # NO trade:  we profit if BTC goes down → adverse = BTC going UP
        adverse_is_down = pos.momentum_side == "YES"

        consecutive = 0
        # Walk backwards from the most recent tick
        items = list(buf)  # snapshot (deque iteration is thread-safe but snapshot is clearer)
        for i in range(len(items) - 1, 0, -1):
            _ts_cur,  price_cur  = items[i]
            _ts_prev, price_prev = items[i - 1]

            if price_prev <= 0:
                break  # guard against zero/uninitialised

            move_pct = (price_cur - price_prev) / price_prev

            if adverse_is_down:
                # adverse = price went down
                if move_pct < -min_move_pct:
                    consecutive += 1
                else:
                    break  # streak broken (flat or up tick)
            else:
                # adverse = price went up
                if move_pct > min_move_pct:
                    consecutive += 1
                else:
                    break  # streak broken

        return consecutive

    def _btc_net_adverse_move(
        self,
        pos: "BracketPosition",
        lookback_secs: float = 1.5,
    ) -> float:
        """
        Return the net BTC price move (as a fraction) in the adverse direction
        over the last *lookback_secs* seconds from pos.btc_tick_buffer.

        Adverse means:
          • momentum_side == "YES" → adverse = BTC went DOWN  → returns positive value
          • momentum_side == "NO"  → adverse = BTC went UP    → returns positive value

        Returns 0.0 if the buffer has fewer than 2 entries or the net move is
        favourable / flat.
        """
        buf = list(pos.btc_tick_buffer)
        if len(buf) < 2:
            return 0.0

        now_ts = time.time()
        cutoff  = now_ts - lookback_secs

        # Most-recent price
        current_price = buf[-1][1]
        if current_price <= 0:
            return 0.0

        # Find the oldest price within the lookback window
        ref_price = 0.0
        for ts, price in buf:
            if ts >= cutoff and price > 0:
                ref_price = price
                break

        if ref_price <= 0:
            ref_price = buf[0][1]   # fall back to oldest entry in buffer
        if ref_price <= 0:
            return 0.0

        net_pct = (current_price - ref_price) / ref_price   # positive = BTC UP

        if pos.momentum_side == "NO":
            # adverse = BTC went UP
            return max(net_pct, 0.0)
        else:
            # adverse = BTC went DOWN
            return max(-net_pct, 0.0)

    # ── Rescue bracket ─────────────────────────────────────────────────────

    async def _check_rescue_bracket(
        self,
        pos: BracketPosition,
        yes_ask: float,
        no_ask: float,
        *,
        yes_bid: float = 0.0,
        no_bid: float = 0.0,
    ) -> None:
        """
        Rescue bracket: when the momentum side falls rescue_trigger_drop_cents
        below entry, exit the position using the cheapest available path:

          Path A — SELL momentum side (preferred when p1_sell_ready and cheaper):
            Sell YES tokens at current bid via FAK.  Locks in realized PnL immediately.
            Always cheaper than buying NO when YES_bid + NO_ask > 1.00 (always true).
            Only available once tokens have settled on-chain (p1_sell_ready=True, ~120s).
            For BTC fast-rescue (5-20s), tokens not settled → falls through to Path B.

          Path B — BUY opposite side (fallback / fast-rescue path):
            Buy NO with USDC in tranches until position is balanced.
            Used when tokens haven't settled, or sell attempt fails/partially fills.

        Design:
          • Trigger: momentum_ask <= entry - rescue_trigger_drop_cents (default 4c)
          • Smart:   compare sell_loss=(entry-YES_bid) vs buy_loss=(entry+NO_ask-1)
                     sell-YES wins when YES_bid + NO_ask > 1.0 (market-maker spread, always true)
          • Stop:    when rescue_filled_shares >= p1_shares - 0.5 (fractional tolerance)
          • Ceiling: opposite_ask must be <= rescue_max_no_price (default 0.52)
          • Retry:   every 2 seconds until balanced
          • On sell completion: HARD_EXITED with realized PnL
          • On buy completion: wire avg fill into p2 fields → BRACKET_COMPLETE

        Max loss (buy path) = (p1_fill + avg_rescue_fill - 1.00) × rescued_shares
        Example: YES@0.58 + NO@0.46 = 1.04 → max loss = $0.40 on 10 shares
        Max loss (sell path) = (entry - sell_fill) × shares
        Example: entry@0.58 sold@0.55 → loss = $0.30 on 10 shares
        """
        if self._runner_state_machine_enabled():
            return
        if pos.phase != BracketPhase.PHASE1_FILLED:
            return
        if pos.hard_exit_reason:
            return  # hard exit already fired (terminal)

        # Runner profile gate: once safe_y is reached (Phase 1 in user terms),
        # rescue is blocked.  The position is a proven winner; rescue would only
        # lock in a bad bracket at an expensive opposite price.
        if bool(getattr(self._cfg, "rescue_phase0_only", False)):
            if pos.safe_opposite_price > 0:
                return

        entry         = pos.p1_fill_price or pos.p1_price
        momentum_ask  = yes_ask if pos.momentum_side == "YES" else no_ask
        opposite_ask  = no_ask  if pos.momentum_side == "YES" else yes_ask
        opposite_token_id = pos.p2_token_id

        if momentum_ask <= 0 or opposite_ask <= 0 or not opposite_token_id:
            return

        # Config params (with safe defaults)
        trigger_drop = float(getattr(self._cfg, "rescue_trigger_drop_cents", 0.04) or 0.04)
        strict_opp_price = float(getattr(self._cfg, "rescue_max_no_price", 0.65) or 0.65)
        max_opp_price = strict_opp_price
        emergency_opp_price = self._rescue_emergency_cap()
        catastrophe_opp_price = self._rescue_catastrophe_cap()
        if (
            bool(getattr(self._cfg, "proven_runner_rescue_strict_cap_only", False))
            and self._is_proven_runner(pos, entry)
        ):
            emergency_opp_price = strict_opp_price
            catastrophe_opp_price = strict_opp_price
        rescue_cooldown = 2.0
        rescue_sell_retry_window_seconds = float(
            getattr(self._cfg, "rescue_sell_retry_window_seconds", 10.0) or 10.0
        )
        rescue_sell_max_attempts_per_window = int(
            getattr(self._cfg, "rescue_sell_max_attempts_per_window", 2) or 2
        )
        rescue_sell_max_total_attempts = int(
            getattr(self._cfg, "rescue_sell_max_total_attempts", 6) or 6
        )
        dead_bid_floor = float(
            getattr(self._cfg, "rescue_post_sell_ready_dead_bid_floor", 0.0) or 0.0
        )

        trigger_threshold = round(entry - trigger_drop, 4)
        now_ts = time.time()
        in_post_unlock_grace = self._rescue_in_post_unlock_grace(pos, now_ts)
        catastrophe_active = self._rescue_catastrophe_active(pos, now_ts)
        rescue_budget_floor_override: float | None = None

        # ── Phase 2 suppression: defer to peak-reversal when safe_y is armed ──
        # OG design: once safe_y has armed, Phase 2 peak-reversal owns the exit.
        # Rescue front-running Phase 2 buys the opposite side at an already-
        # expensive price and permanently blocks the cheap harvest path.
        # Only bypass this suppression if bracket cost is already catastrophic
        # (>cap+8c), meaning even Phase 2 can no longer produce a good outcome.
        if (
            pos.safe_opposite_price > 0                               # safe_y armed
            and bool(getattr(self._cfg, "phase2_peak_reversal_mode", False))
            and self._phase2_attempt_open(pos)                        # Phase 2 still owns this runner
            and not pos.p2_resting_order_id
        ):
            _suppress_bc_cap = float(getattr(self._cfg, "rescue_max_bracket_cost", 0.0) or 0.0)
            _projected_bc    = round(entry + opposite_ask, 4)
            _catastrophic    = _suppress_bc_cap > 0 and _projected_bc > _suppress_bc_cap + 0.08
            if not _catastrophic:
                logger.debug(
                    "BracketExecutor: rescue deferred — Phase 2 armed at safe_y={:.3f}  "
                    "asset={}  opp={:.3f}  bc_proj={:.3f}  position_id={}",
                    pos.safe_opposite_price, pos.asset, opposite_ask, _projected_bc, pos.position_id,
                )
                return

        # ── BTC early rescue trigger ─────────────────────────────────────
        # When btc_rescue_early_enabled=true we bypass the Polymarket
        # confirmation window entirely when BTC shows N consecutive adverse
        # ticks.  Because BTC leads Polymarket by 0.5-2s, firing here means
        # we buy the opposite side while Polymarket still shows the cheap
        # pre-reversal price — before the ask reprices upward.
        #
        # Safety guard — btc_rescue_min_hold_seconds (default 15s) prevents
        # the early trigger from firing too soon after Phase 1 fill (avoids
        # noise on the very first few ticks after entry).
        #
        # The flag btc_rescue_early_fired is set True to prevent this block
        # from re-running on subsequent ticks once rescue_triggered is set.
        if (
            not pos.rescue_triggered
            and not pos.btc_rescue_early_fired
            and bool(getattr(self._cfg, "btc_rescue_early_enabled", False))
        ):
            min_hold      = float(getattr(self._cfg, "btc_rescue_min_hold_seconds", 15.0) or 15.0)
            lookback_secs = float(getattr(self._cfg, "btc_rescue_lookback_seconds", 1.5) or 1.5)
            min_net_move  = float(getattr(self._cfg, "btc_rescue_min_net_move_pct", 0.0008) or 0.0008)
            held_secs     = time.time() - pos.p1_filled_at if pos.p1_filled_at > 0 else 0.0
            net_adv_move  = self._btc_net_adverse_move(pos, lookback_secs=lookback_secs)

            if held_secs >= min_hold and net_adv_move >= min_net_move:
                # BTC has moved adversely by min_net_move% in the last lookback_secs.
                # Fire rescue NOW — before Polymarket has had time to reprice.
                # BTC leads Polymarket by 0.5-2s so opposite_ask is still at the
                # cheap pre-reprice price.  Net-move check is robust to choppy ticks
                # (unlike consecutive-tick check which breaks on any neutral tick).
                pos.rescue_triggered             = True
                pos.btc_rescue_early_fired       = True
                pos.btc_rescue_opp_ask_snapshot  = opposite_ask  # lock in pre-reprice price
                now_ts = time.time()
                pos.rescue_triggered_at          = now_ts
                logger.info(
                    "BracketExecutor: ⚡ BTC EARLY RESCUE — net BTC adverse move {:.4%}  "
                    "asset={}  entry={:.4f}  momentum_now={:.4f}  "
                    "opposite_ask={:.4f}  held={:.1f}s  position_id={}",
                    net_adv_move, pos.asset, entry, momentum_ask,
                    opposite_ask, held_secs, pos.position_id,
                )
                self._audit({
                    "type": "RESCUE_TRIGGERED_BTC_EARLY",
                    "position_id": pos.position_id,
                    "asset": pos.asset,
                    "entry_price": entry,
                    "momentum_ask": round(momentum_ask, 4),
                    "trigger_threshold": round(trigger_threshold, 4),
                    "opposite_ask": round(opposite_ask, 4),
                    "btc_net_adverse_move_pct": round(net_adv_move * 100, 4),
                    "btc_lookback_secs": lookback_secs,
                    "held_seconds": round(held_secs, 1),
                    "p1_shares": pos.p1_shares,
                    "execution_mode": self.execution_mode,
                    "ts": now_ts,
                    "ts_iso": datetime.utcnow().isoformat() + "+00:00",
                })

        # ── Check / set trigger (with confirmation window) ───────────────
        # Price must stay below the threshold for rescue_confirm_seconds before
        # we actually start buying. This filters out brief noise bounces that
        # recover on their own — like a 12s dip on a correct-direction trade.
        confirm_secs = float(getattr(self._cfg, "rescue_confirm_seconds", 20.0) or 20.0)
        now_ts = time.time()

        if not pos.rescue_triggered:
            if momentum_ask > trigger_threshold:
                # Price recovered above threshold — reset confirmation clock
                pos.rescue_threshold_hit_at = 0.0
                return
            # Price is at or below threshold
            if pos.rescue_threshold_hit_at <= 0:
                gap_below_trigger = trigger_threshold - momentum_ask
                if gap_below_trigger > 0.03:
                    # Already 3c+ past trigger on first detection — market clearly broken.
                    # Backdate the clock so confirmation is satisfied on the very next tick.
                    # Avoids 1s wait while price crashes further (e.g. sudden 10c jump).
                    pos.rescue_threshold_hit_at = now_ts - confirm_secs
                    # If gap is deep enough, flag for ceiling bypass so rescue executes
                    # immediately at market instead of spinning until ask drops to ceiling.
                    _dc_bypass_cents = float(
                        getattr(self._cfg, "rescue_deep_cross_ceiling_bypass_cents", 0.06)
                    )
                    if gap_below_trigger >= _dc_bypass_cents:
                        pos.rescue_deep_cross = True
                    logger.info(
                        "BracketExecutor: ⏱ RESCUE deep cross — instant confirm  "
                        "asset={}  entry={:.4f}  momentum_now={:.4f}  trigger={:.4f}  "
                        "gap={:.2f}c  ceiling_bypass={}  position_id={}",
                        pos.asset, entry, momentum_ask, trigger_threshold,
                        gap_below_trigger * 100, pos.rescue_deep_cross, pos.position_id,
                    )
                else:
                    # Just crossed — start normal confirmation clock
                    pos.rescue_threshold_hit_at = now_ts
                    logger.info(
                        "BracketExecutor: ⏱ RESCUE threshold crossed — confirming for {:.0f}s  "
                        "asset={}  entry={:.4f}  momentum_now={:.4f}  trigger={:.4f}  position_id={}",
                        confirm_secs, pos.asset, entry, momentum_ask, trigger_threshold, pos.position_id,
                    )
                return
            # Check if price has stayed below threshold long enough
            elapsed = now_ts - pos.rescue_threshold_hit_at
            if elapsed < confirm_secs:
                return  # still confirming — wait
            # Confirmed: price stayed below threshold for confirm_secs
            pos.rescue_triggered    = True
            pos.rescue_triggered_at = now_ts
            logger.info(
                "BracketExecutor: 🚨 RESCUE confirmed  asset={}  "
                "entry={:.4f}  momentum_now={:.4f}  trigger={:.4f}  "
                "opposite_ask={:.4f}  held_below_trigger={:.1f}s  position_id={}",
                pos.asset, entry, momentum_ask, trigger_threshold,
                opposite_ask, elapsed, pos.position_id,
            )
            self._audit({
                "type": "RESCUE_TRIGGERED",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "entry_price": entry,
                "momentum_ask": round(momentum_ask, 4),
                "trigger_threshold": round(trigger_threshold, 4),
                "opposite_ask": round(opposite_ask, 4),
                "p1_shares": pos.p1_shares,
                "seconds_below_trigger": round(elapsed, 1),
                "execution_mode": self.execution_mode,
                "ts": now_ts,
                "ts_iso": datetime.utcnow().isoformat() + "+00:00",
            })

        # ── Already triggered — check how many more shares we need ───────
        shares_needed = pos.p1_shares - pos.rescue_filled_shares
        if shares_needed < 0.5:
            # Balanced within tolerance — should have transitioned already
            return

        if self._hold_proven_runner_against_expensive_opposite(
            pos,
            entry=entry,
            momentum_ask=momentum_ask,
            opposite_ask=opposite_ask,
            context="rescue",
        ):
            return

        # Price ceiling: now split by rescue regime.
        #
        # Pre-sell-ready (<120s): rescue is the only immediate defense, so a wider
        # emergency cap is allowed.
        # Post-sell-ready grace: for a short window after unlock, we still allow the
        # emergency cap to avoid dumping into a dead bid the moment sells unblock.
        # Beyond grace: revert to the strict cap and prefer selling the original leg.
        _momentum_bid = yes_bid if pos.momentum_side == "YES" else no_bid
        if not pos.p1_sell_ready or in_post_unlock_grace:
            max_opp_price = catastrophe_opp_price if catastrophe_active else emergency_opp_price
        _sell_path_ready = (
            pos.p1_sell_ready
            and _momentum_bid > 0
            and bool(pos.p1_token_id)
        )
        _dead_sell_book = _sell_path_ready and dead_bid_floor > 0 and _momentum_bid < dead_bid_floor
        _ceiling_blocked = opposite_ask > max_opp_price and not pos.rescue_deep_cross
        _recovery_cancel_price = max(
            float(getattr(self._cfg, "hard_exit_stop_price", 0.0) or 0.0),
            round(
                entry - float(getattr(self._cfg, "crossback_stop_buffer", 0.0) or 0.0),
                6,
            ),
        )
        if opposite_ask > max_opp_price and pos.rescue_deep_cross:
            # Deep cross detected on entry (gap >= rescue_deep_cross_ceiling_bypass_cents).
            # Bypass the ceiling entirely — being unhedged while the market runs away is
            # far worse than paying a few extra cents for the rescue buy.
            logger.info(
                "BracketExecutor: ⚡ rescue ceiling BYPASSED (deep cross)  "
                "asset={}  opposite_ask={:.4f}  ceiling={:.4f}  position_id={}",
                pos.asset, opposite_ask, max_opp_price, pos.position_id,
            )
        if _ceiling_blocked:
            if not _sell_path_ready:
                _washout_override = self._rescue_pre_sell_catastrophe_override(
                    pos=pos,
                    entry=entry,
                    opposite_ask=opposite_ask,
                )
                if _washout_override is not None:
                    max_opp_price = float(_washout_override["hard_ceiling"])
                    rescue_budget_floor_override = float(_washout_override["catastrophe_floor"])
                    catastrophe_active = True
                    _ceiling_blocked = False
                    logger.warning(
                        "BracketExecutor: 🚨 rescue catastrophe override — ugly hedge beats washout  "
                        "asset={}  opposite_ask={:.4f}  allowed_cap={:.4f}  projected_floor={:.4f}  "
                        "full_washout_floor={:.4f}  min_improvement={:.4f}  position_id={}",
                        pos.asset,
                        opposite_ask,
                        max_opp_price,
                        _washout_override["projected_floor_now"],
                        _washout_override["full_washout_floor"],
                        _washout_override["min_improvement_per_share"],
                        pos.position_id,
                    )
                    self._audit({
                        "type": "RESCUE_CATASTROPHE_OVERRIDE",
                        "position_id": pos.position_id,
                        "asset": pos.asset,
                        "entry_price": round(entry, 4),
                        "opposite_ask": round(opposite_ask, 4),
                        "allowed_cap": round(max_opp_price, 4),
                        "projected_floor_per_share": round(_washout_override["projected_floor_now"], 6),
                        "full_washout_floor_per_share": round(_washout_override["full_washout_floor"], 6),
                        "min_improvement_per_share": round(_washout_override["min_improvement_per_share"], 6),
                        "min_floor_per_share": round(rescue_budget_floor_override, 6),
                        "execution_mode": self.execution_mode,
                        "ts": now_ts,
                        "ts_iso": datetime.utcnow().isoformat() + "+00:00",
                    })
                else:
                    logger.debug(
                        "BracketExecutor: rescue waiting — opposite price above ceiling  "
                        "asset={}  opposite_ask={:.4f}  ceiling={:.4f}  position_id={}",
                        pos.asset, opposite_ask, max_opp_price, pos.position_id,
                    )
                    return
            if momentum_ask >= _recovery_cancel_price:
                logger.info(
                    "BracketExecutor: ↩ rescue cancelled on recovery  asset={}  "
                    "momentum_now={:.4f}  recovery_floor={:.4f}  opposite_ask={:.4f}  "
                    "ceiling={:.4f}  position_id={}",
                    pos.asset, momentum_ask, _recovery_cancel_price,
                    opposite_ask, max_opp_price, pos.position_id,
                )
                pos.rescue_triggered = False
                pos.rescue_threshold_hit_at = 0.0
                pos.rescue_triggered_at = 0.0
                pos.rescue_last_attempt_ts = 0.0
                pos.rescue_deep_cross = False
                self._clear_rescue_sell_tracking(pos)
                pos.btc_rescue_early_fired = False
                pos.btc_rescue_opp_ask_snapshot = 0.0
                self._audit({
                    "type": "RESCUE_CANCELLED_RECOVERY",
                    "position_id": pos.position_id,
                    "asset": pos.asset,
                    "entry_price": round(entry, 4),
                    "momentum_now": round(momentum_ask, 4),
                    "recovery_floor": round(_recovery_cancel_price, 4),
                    "opposite_ask": round(opposite_ask, 4),
                    "ceiling": round(max_opp_price, 4),
                    "execution_mode": self.execution_mode,
                    "ts": now_ts,
                    "ts_iso": datetime.utcnow().isoformat() + "+00:00",
                })
                return
            if in_post_unlock_grace and _dead_sell_book:
                _grace_cap = catastrophe_opp_price if catastrophe_active else emergency_opp_price
                if opposite_ask <= _grace_cap:
                    logger.warning(
                        "BracketExecutor: 🚑 rescue grace override — dead sell book after unlock  "
                        "asset={}  sell_bid={:.4f}  dead_bid_floor={:.4f}  opposite_ask={:.4f}  "
                        "grace_cap={:.4f}  catastrophe_active={}  position_id={}",
                        pos.asset,
                        _momentum_bid,
                        dead_bid_floor,
                        opposite_ask,
                        _grace_cap,
                        catastrophe_active,
                        pos.position_id,
                    )
                    _ceiling_blocked = False
                    max_opp_price = _grace_cap
                else:
                    # Critical: once we've observed a dead sell book AND the
                    # opposite side is already above the bounded emergency cap,
                    # do not allow the position to degrade into the old
                    # post-grace "force sell at any bid" path. Latch hold-only
                    # so later ticks after grace expiry stop retrying the same
                    # losing decision.
                    pos.rescue_sell_hold_only = True
                    logger.warning(
                        "BracketExecutor: 🚧 rescue grace hold latched — dead sell book and opposite above emergency cap  "
                        "asset={}  sell_bid={:.4f}  opposite_ask={:.4f}  grace_cap={:.4f}  "
                        "position_id={}",
                        pos.asset,
                        _momentum_bid,
                        opposite_ask,
                        _grace_cap,
                        pos.position_id,
                    )
                    return
            if _ceiling_blocked:
                # Sell path available — bypass ceiling; buy-NO will be skipped below
                logger.info(
                    "BracketExecutor: 🔄 rescue ceiling blocked ({:.4f}>{:.4f}) but "
                    "sell-path ready — forcing sell-position exit  asset={}  position_id={}",
                    opposite_ask, max_opp_price, pos.asset, pos.position_id,
                )

        # ── Dynamic bracket-cost cap ──────────────────────────────────────
        # If rescue would guarantee a loss beyond rescue_max_bracket_cost,
        # skip this tick. rescue_triggered stays True so the bot re-checks
        # each tick — if opposite price improves rescue executes at a better
        # price; if the window closes without rescue the position settles as
        # a first-leg result (potential win if direction was correct).
        # Dynamic bracket-cost cap only applies to buy-NO path (ceiling not blocked).
        # When sell-path is forced (ceiling blocked), skip cost cap — sell doesn't
        # add to bracket cost, it just exits the position.
        _max_rescue_bc = float(getattr(self._cfg, "rescue_max_bracket_cost", 0.0) or 0.0)
        if _max_rescue_bc > 0 and not _ceiling_blocked:
            _projected_bc = round(entry + opposite_ask, 4)
            if _projected_bc > _max_rescue_bc:
                logger.info(
                    "BracketExecutor: ⛔ RESCUE COST-CAP — bracket {:.3f} > max {:.3f}  "
                    "asset={}  entry={:.3f}  opp={:.3f}  position_id={}",
                    _projected_bc, _max_rescue_bc, pos.asset, entry, opposite_ask, pos.position_id,
                )
                return

        # Cooldown between attempts
        now_ts = time.time()
        if pos.rescue_last_attempt_ts > 0 and (now_ts - pos.rescue_last_attempt_ts) < rescue_cooldown:
            return

        # Minimum notional check (Polymarket $1 minimum)
        min_notional = float(getattr(self._cfg, "min_order_notional_usd", 1.0) or 1.0)
        notional = round(shares_needed * opposite_ask, 4)
        if notional < min_notional:
            logger.debug(
                "BracketExecutor: rescue waiting — notional below minimum  "
                "asset={}  notional={:.4f}  min={:.2f}  position_id={}",
                pos.asset, notional, min_notional, pos.position_id,
            )
            return

        # ── Path A: Sell momentum side (ceiling blocked — NO too expensive to hedge) ──
        #
        # Priority rule: if opposite is within the cap (ceiling NOT blocked), always
        # prefer buying NO to lock the bracket immediately — this captures the hedge
        # at the current price and prevents the crash-through-floor scenario where
        # YES gaps past every sell level before the order reaches the exchange.
        # Sell path only activates when NO is too expensive (_ceiling_blocked), i.e.
        # there is no affordable hedge and selling is the only way to cut the loss.
        #
        # Constraint: tokens take ~120s to credit on-chain.  Before that, the API
        # rejects sell orders → skip to Path B (buy-NO).
        #
        # Partial sell: shares sold have PnL locked; remaining shares fall through
        # to Path B (buy-NO) on this same tick or the next rescue retry.
        momentum_bid = yes_bid if pos.momentum_side == "YES" else no_bid
        _can_sell_rescue = (
            pos.p1_sell_ready                   # tokens credited on-chain (~120s)
            and momentum_bid > 0                 # have a sellable bid price
            and pos.p1_token_id                  # have the token ID to sell
        )
        if pos.rescue_sell_hold_only and not in_post_unlock_grace:
            logger.warning(
                "BracketExecutor: 🪫 rescue hold-only — dead sell book already acknowledged  "
                "asset={}  sell_bid={:.4f}  opposite_ask={:.4f}  position_id={}",
                pos.asset, momentum_bid, opposite_ask, pos.position_id,
            )
            return
        if _can_sell_rescue:
            _sell_loss = round(entry - momentum_bid, 4)
            _buy_loss  = round(entry + opposite_ask - 1.0, 4)
            logger.info(
                "BracketExecutor: 🔀 Rescue exit decision  asset={}  "
                "sell_loss={:.4f}  buy_loss={:.4f}  sell_bid={:.4f}  opp_ask={:.4f}  "
                "ceiling_blocked={}  p1_sell_ready={}  position_id={}",
                pos.asset, _sell_loss, _buy_loss, momentum_bid, opposite_ask,
                _ceiling_blocked, pos.p1_sell_ready, pos.position_id,
            )
            if _ceiling_blocked:
                # ── Minimum sell bid floor (ceiling-blocked path) ──────────────
                # When the opposite side is too expensive to buy (_ceiling_blocked),
                # selling is the only exit option.  But if the sell book itself is at
                # trash prices (e.g. 5¢-8¢), executing burns almost the full notional
                # while settlement still has non-zero value.  Latch hold_only so the
                # position rides to settlement rather than crystallising a near-total loss.
                _rescue_min_bid = float(
                    getattr(self._cfg, "rescue_sell_minimum_bid", 0.0) or 0.0
                )
                if _ceiling_blocked and _rescue_min_bid > 0 and momentum_bid < _rescue_min_bid:
                    pos.rescue_sell_hold_only = True
                    logger.warning(
                        "BracketExecutor: 🚧 rescue sell floor — bid {:.4f} below minimum {:.4f}, "
                        "holding to settlement  asset={}  entry={:.4f}  position_id={}",
                        momentum_bid, _rescue_min_bid, pos.asset, entry, pos.position_id,
                    )
                    self._audit({
                        "type": "RESCUE_SELL_FLOOR_HOLD",
                        "position_id": pos.position_id,
                        "asset": pos.asset,
                        "entry": round(entry, 4),
                        "momentum_bid": round(momentum_bid, 4),
                        "rescue_sell_minimum_bid": _rescue_min_bid,
                        "opposite_ask": round(opposite_ask, 4),
                    })
                    return
                self._prune_attempt_timestamps(
                    pos.rescue_sell_attempt_timestamps,
                    now_ts,
                    rescue_sell_retry_window_seconds,
                )
                if pos.rescue_sell_attempt_count >= rescue_sell_max_total_attempts:
                    _dead_book_cap = catastrophe_opp_price if catastrophe_active else emergency_opp_price
                    if in_post_unlock_grace and opposite_ask <= _dead_book_cap:
                        logger.warning(
                            "BracketExecutor: 🚑 rescue sell dead-book stop — switching to emergency buy  "
                            "asset={}  attempts={}  sell_bid={:.4f}  opposite_ask={:.4f}  "
                            "cap={:.4f}  catastrophe_active={}  position_id={}",
                            pos.asset,
                            pos.rescue_sell_attempt_count,
                            momentum_bid,
                            opposite_ask,
                            _dead_book_cap,
                            catastrophe_active,
                            pos.position_id,
                        )
                        _can_sell_rescue = False
                        _ceiling_blocked = False
                        max_opp_price = _dead_book_cap
                    else:
                        pos.rescue_sell_hold_only = True
                        logger.warning(
                            "BracketExecutor: 🛑 rescue sell dead-book stop — holding to settlement  "
                            "asset={}  attempts={}  sell_bid={:.4f}  opposite_ask={:.4f}  "
                            "position_id={}",
                            pos.asset,
                            pos.rescue_sell_attempt_count,
                            momentum_bid,
                            opposite_ask,
                            pos.position_id,
                        )
                        return
                elif len(pos.rescue_sell_attempt_timestamps) >= rescue_sell_max_attempts_per_window:
                    logger.debug(
                        "BracketExecutor: rescue sell retry throttled  asset={}  attempts_in_window={}  "
                        "window_seconds={:.1f}  position_id={}",
                        pos.asset,
                        len(pos.rescue_sell_attempt_timestamps),
                        rescue_sell_retry_window_seconds,
                        pos.position_id,
                    )
                    return
                if not _can_sell_rescue:
                    _sell_result = None
                else:
                    pos.rescue_sell_attempt_count += 1
                    pos.rescue_sell_attempt_timestamps.append(now_ts)
                    # Selling is cheaper — OR buy-NO is ceiling-blocked (sell is only option)
                    _sell_price = round(momentum_bid, 2)
                    self._audit({
                        "type": "RESCUE_SELL_ATTEMPT",
                        "position_id": pos.position_id,
                        "asset": pos.asset,
                        "entry": round(entry, 4),
                        "sell_price": _sell_price,
                        "sell_loss": _sell_loss,
                        "buy_loss": _buy_loss,
                        "shares": round(shares_needed, 4),
                        "p1_sell_ready": pos.p1_sell_ready,
                        "execution_mode": self.execution_mode,
                        "ts": now_ts,
                        "ts_iso": datetime.utcnow().isoformat() + "+00:00",
                    })
                    logger.info(
                        "BracketExecutor: 💰 Rescue SELL chosen  asset={}  "
                        "sell@{:.4f}  saves={:.4f}/share vs buy-NO  shares={:.2f}  position_id={}",
                        pos.asset, _sell_price, _buy_loss - _sell_loss, shares_needed, pos.position_id,
                    )
                    try:
                        _sell_result = await self._client.place_sell_order(
                            token_id=pos.p1_token_id,
                            price=_sell_price,
                            size=shares_needed,
                            entry_style="FOLLOW_TAKER_PARTIAL",  # FAK: partial fills on thin books vs FOK which cancels entirely
                        )
                    except Exception as _sell_exc:
                        _sell_exc_str = str(_sell_exc)
                        if self._is_allowance_failure(_sell_exc_str):
                            # "not enough balance / allowance" after a sell attempt is AMBIGUOUS —
                            # the sell order may already be reserved or matched on-chain.
                            # Do NOT increment fail count. Return and let the next tick re-evaluate.
                            logger.warning(
                                "BracketExecutor: rescue sell allowance error (ambiguous — may be "
                                "already matched) — NOT counting as failure, will retry next tick  "
                                "asset={}  sell_price={:.4f}  error={}  position_id={}",
                                pos.asset, _sell_price, _sell_exc_str, pos.position_id,
                            )
                            return
                        logger.warning(
                            "BracketExecutor: rescue sell order failed — falling back to buy-NO  "
                            "asset={}  sell_price={:.4f}  error={}  fail_count={}  position_id={}",
                            pos.asset, _sell_price, _sell_exc_str,
                            pos.rescue_sell_fail_count + 1, pos.position_id,
                        )
                        pos.rescue_sell_fail_count += 1
                        _sell_result = None

                if _sell_result:
                    _sell_status    = str(_sell_result.get("status") or "").upper()
                    _sell_order_id  = str(_sell_result.get("exchange_order_id") or "")
                    _sell_fill_px   = float(
                        _sell_result.get("average_fill_price")
                        or _sell_result.get("price")
                        or _sell_price
                    )
                    _sell_fill_size = float(
                        _sell_result.get("filled_size") or _sell_result.get("size") or 0.0
                    )
                    # CRITICAL: MATCHED/FILLED with fill_size=0 → infer full fill.
                    # Polymarket sometimes returns MATCHED + filled_size=0 (same bug seen on buy path).
                    # The sell DID execute on-chain. Treating this as a failure increments
                    # rescue_sell_fail_count and risks nuclear firing on an already-filled position.
                    # Mirror the guard that already exists on the buy path.
                    if ("MATCHED" in _sell_status or "FILLED" in _sell_status) and _sell_fill_size < 1e-6:
                        logger.warning(
                            "BracketExecutor: rescue sell MATCHED/FILLED with fill_size=0 — "
                            "inferring full fill of {:.2f} shares (Polymarket API gap)  "
                            "asset={}  status={}  position_id={}",
                            shares_needed, pos.asset, _sell_status, pos.position_id,
                        )
                        _sell_fill_size = shares_needed
                    _sell_filled = (
                        _sell_fill_size > 0
                        and ("MATCHED" in _sell_status or "FILLED" in _sell_status)
                    )
                    if _sell_filled:
                        self._apply_rescue_sell_fill(
                            pos,
                            fill_price=_sell_fill_px,
                            fill_size=_sell_fill_size,
                            now_ts=now_ts,
                            source="inline_result",
                        )
                        _remaining = float(pos.p1_shares or 0.0)
                        if _remaining <= 0.5:
                            # Full sell — exit cleanly
                            return
                        else:
                            # Partial sell — reduce p1_shares and fall through to
                            # buy-NO for remaining shares on this same attempt.
                            shares_needed = _remaining
                            logger.info(
                                "BracketExecutor: ⚡ Rescue SELL partial {:.2f}/{:.2f}  "
                                "pnl=${:.4f} locked  buying NO for {:.2f} remaining  "
                                "asset={}  position_id={}",
                                _sell_fill_size, pos.p1_shares + _sell_fill_size,
                                round(pos.actual_pnl_usd, 4), _remaining, pos.asset, pos.position_id,
                            )
                            # Fall through to buy-NO for remaining shares below
                    else:
                        if _sell_order_id and _sell_status not in {"CANCELLED", "EXPIRED", "FAILED", "REJECTED"}:
                            pos.rescue_sell_pending_order_id = _sell_order_id
                            pos.rescue_sell_pending_shares = round(shares_needed, 6)
                            pos.rescue_sell_pending_price = _sell_fill_px or _sell_price
                            logger.warning(
                                "BracketExecutor: rescue sell pending — blocking buy-NO fallback  "
                                "asset={}  status={}  sell_price={:.4f}  order_id={}  position_id={}",
                                pos.asset, _sell_status, _sell_price, _sell_order_id, pos.position_id,
                            )
                            return
                        logger.info(
                            "BracketExecutor: Rescue sell zero fill — falling back to buy-NO  "
                            "asset={}  status={}  sell_price={:.4f}  fail_count={}  position_id={}",
                            pos.asset, _sell_status, _sell_price,
                            pos.rescue_sell_fail_count + 1, pos.position_id,
                        )
                        pos.rescue_sell_fail_count += 1
                        # Fall through to buy-NO below

        # When ceiling is blocked but sell path was attempted above, do NOT fall
        # through to buy-NO unless we're in the short post-unlock grace and have
        # explicitly promoted this to an emergency buy. Outside grace, dead-book
        # spirals should stop retrying and hold rather than looping for the entire
        # window or reintroducing a nuclear overpay.
        if _ceiling_blocked:
            if pos.rescue_sell_attempt_count >= rescue_sell_max_total_attempts:
                _bounded_cap = catastrophe_opp_price if catastrophe_active else emergency_opp_price
                if in_post_unlock_grace and opposite_ask <= _bounded_cap:
                    logger.warning(
                        "BracketExecutor: 🚑 rescue bounded emergency buy — max sell attempts reached inside grace  "
                        "asset={}  attempts={}  opposite_ask={:.4f}  emergency_cap={:.4f}  position_id={}",
                        pos.asset,
                        pos.rescue_sell_attempt_count,
                        opposite_ask,
                        _bounded_cap,
                        pos.position_id,
                    )
                    _ceiling_blocked = False
                    max_opp_price = _bounded_cap
                else:
                    pos.rescue_sell_hold_only = True
                    logger.warning(
                        "BracketExecutor: 🛑 rescue hold-only — max sell attempts reached  "
                        "asset={}  attempts={}  opposite_ask={:.4f}  position_id={}",
                        pos.asset,
                        pos.rescue_sell_attempt_count,
                        opposite_ask,
                        pos.position_id,
                    )
                    return
            elif not in_post_unlock_grace:
                return

            _nuclear_threshold = int(
                getattr(self._cfg, "rescue_nuclear_sell_fail_threshold", 5) or 5
            )
            if pos.rescue_sell_fail_count < _nuclear_threshold:
                return
            _nuclear_cap = catastrophe_opp_price if catastrophe_active else emergency_opp_price
            if opposite_ask > _nuclear_cap:
                pos.rescue_sell_hold_only = True
                logger.warning(
                    "BracketExecutor: 🚧 nuclear suppressed — opposite above allowed cap  "
                    "asset={}  opposite_ask={:.4f}  allowed_cap={:.4f}  catastrophe_active={}  position_id={}",
                    pos.asset,
                    opposite_ask,
                    _nuclear_cap,
                    catastrophe_active,
                    pos.position_id,
                )
                return
            # ── Nuclear exit — sell failed too many times, buy opposite at market ──
            logger.warning(
                "BracketExecutor: ☢️  BOUNDED NUCLEAR RESCUE — sell failed {:d} times inside grace, "
                "force-buying opposite within allowed cap  asset={}  opposite_ask={:.4f}  "
                "entry={:.4f}  estimated_bracket_loss={:.4f}  position_id={}",
                pos.rescue_sell_fail_count, pos.asset, opposite_ask,
                entry, round(entry + opposite_ask - 1.0, 4), pos.position_id,
            )
            self._audit({
                "type": "RESCUE_NUCLEAR_TRIGGERED",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "entry_price": entry,
                "opposite_ask": round(opposite_ask, 4),
                "sell_fail_count": pos.rescue_sell_fail_count,
                "estimated_bracket_loss_usd": round((entry + opposite_ask - 1.0) * shares_needed, 4),
                "estimated_total_loss_usd": round(entry * shares_needed, 4),
                "savings_vs_total_loss_usd": round((1.0 - opposite_ask) * shares_needed, 4),
                "execution_mode": self.execution_mode,
                "ts": now_ts,
                "ts_iso": datetime.utcnow().isoformat() + "+00:00",
            })
            max_opp_price = _nuclear_cap
            _ceiling_blocked = False

        # FAK sweep: determine the fill-price ceiling for this rescue attempt.
        #
        # BTC early rescue path (first attempt only):
        #   Use the snapshot price captured at detection time + a small slippage
        #   buffer.  This preserves the BTC-leads-Polymarket timing advantage —
        #   we detected opposite_ask=0.36 BEFORE Polymarket repriced, so we
        #   should fill near 0.36, not at whatever the book shows 0.5s later.
        #   If the first attempt fails (market moved past snapshot+buffer before
        #   the order reached the exchange), fall back to max_opp_price on retry
        #   so rescue isn't permanently blocked on a stale ceiling.
        #
        # All other paths (Polymarket trigger, retry):
        #   Submit at max_opp_price (rescue_max_no_price = 0.65).
        #   FOLLOW_TAKER fills at the actual best ask, not the ceiling — so we
        #   pay the real market price, not 0.65.  One shot, fills immediately.
        _btc_fill_slippage = float(getattr(self._cfg, "btc_rescue_fill_slippage_cents", 0.03))
        _is_first_btc_attempt = (
            pos.btc_rescue_early_fired
            and pos.btc_rescue_opp_ask_snapshot > 0
            and pos.rescue_filled_shares == 0       # no shares filled yet = first attempt
            and pos.rescue_last_attempt_ts == 0     # rescue_last_attempt_ts set AFTER this block
        )
        if _is_first_btc_attempt:
            _snap_ceiling = round(pos.btc_rescue_opp_ask_snapshot + _btc_fill_slippage, 2)
            target_price = min(_snap_ceiling, max_opp_price, 0.99)
            logger.info(
                "BracketExecutor: 🎯 BTC rescue first attempt — using snapshot ceiling "
                "{:.3f} + {:.0f}c buffer = {:.3f}  (max_opp={:.3f})  position_id={}",
                pos.btc_rescue_opp_ask_snapshot, _btc_fill_slippage * 100,
                target_price, max_opp_price, pos.position_id,
            )
        elif pos.rescue_deep_cross:
            # Deep cross ceiling bypassed — follow the actual ask + small buffer.
            # We already passed the ceiling gate above, so fill at market regardless
            # of what max_opp_price says.  Cap at 0.99 to avoid absurd prices.
            _dc_slippage = float(getattr(self._cfg, "rescue_deep_cross_slippage_cents", 0.02))
            target_price = min(round(opposite_ask + _dc_slippage, 2), 0.99)
            logger.info(
                "BracketExecutor: ⚡ deep cross rescue — market-following price  "
                "opposite_ask={:.4f}  slippage={:.0f}c  target={:.4f}  position_id={}",
                opposite_ask, _dc_slippage * 100, target_price, pos.position_id,
            )
        else:
            target_price = min(round(max_opp_price, 2), 0.99)

        if self._bracket_budget_enabled():
            rescue_budget_floor = (
                rescue_budget_floor_override
                if rescue_budget_floor_override is not None
                else self._rescue_budget_floor_per_share(
                    emergency_mode=(not pos.p1_sell_ready) or in_post_unlock_grace,
                    catastrophe_mode=catastrophe_active,
                )
            )
            projected_floor = self._projected_bracket_floor_per_share(entry, target_price)
            if projected_floor < rescue_budget_floor:
                logger.warning(
                    "BracketExecutor: rescue buy blocked by bracket budget  asset={}  "
                    "entry={:.4f}  target={:.4f}  projected_floor={:.4f}  min_floor={:.4f}  "
                    "catastrophe_active={}  in_grace={}  sell_ready={}  position_id={}",
                    pos.asset,
                    entry,
                    target_price,
                    projected_floor,
                    rescue_budget_floor,
                    catastrophe_active,
                    in_post_unlock_grace,
                    pos.p1_sell_ready,
                    pos.position_id,
                )
                self._audit({
                    "type": "RESCUE_BUDGET_BLOCKED",
                    "position_id": pos.position_id,
                    "asset": pos.asset,
                    "entry_price": round(entry, 4),
                    "target_price": round(target_price, 4),
                    "projected_floor_per_share": projected_floor,
                    "min_floor_per_share": rescue_budget_floor,
                    "catastrophe_active": catastrophe_active,
                    "in_post_unlock_grace": in_post_unlock_grace,
                    "sell_ready": pos.p1_sell_ready,
                    "execution_mode": self.execution_mode,
                    "ts": now_ts,
                    "ts_iso": datetime.utcnow().isoformat() + "+00:00",
                })
                return

        logger.info(
            "BracketExecutor: 🛡 Rescue buying opposite  asset={}  "
            "entry={:.4f}  opposite_ask={:.4f}  target={:.4f}  "
            "shares_needed={:.2f}  already_rescued={:.2f}  position_id={}",
            pos.asset, entry, opposite_ask, target_price,
            shares_needed, pos.rescue_filled_shares, pos.position_id,
        )

        pos.rescue_last_attempt_ts = now_ts

        buy_retry_step = float(getattr(self._cfg, "phase2_fok_retry_slippage", 0.02) or 0.02)
        rescue_attempt_prices = self._build_bounded_buy_taker_attempt_prices(
            first_price=target_price,
            hard_ceiling=max_opp_price,
            step=buy_retry_step,
            shares=shares_needed,
            min_notional=float(getattr(self._cfg, "min_order_notional_usd", 1.0) or 1.0),
        )
        last_status = ""
        last_target_price = target_price
        last_order_id = ""
        rescue_base_client_order_id = self._rescue_buy_client_order_id(pos)
        for attempt_idx, attempt_price in enumerate(rescue_attempt_prices):
            rescue_client_order_id = (
                rescue_base_client_order_id
                if attempt_idx == 0
                else f"{rescue_base_client_order_id}-a{attempt_idx}"
            )
            last_target_price = attempt_price
            try:
                result = await self._client.place_buy_order(
                    token_id=opposite_token_id,
                    price=attempt_price,
                    size=shares_needed,
                    entry_style="FOLLOW_TAKER_PARTIAL",
                    client_order_id=rescue_client_order_id,
                )
            except Exception as exc:
                pos.rescue_buy_pending_client_order_id = rescue_client_order_id
                pos.rescue_buy_pending_shares = round(shares_needed, 6)
                pos.rescue_buy_pending_price = attempt_price
                reconciled = await self._reconcile_ambiguous_phase1_submission(
                    token_id=opposite_token_id,
                    market_id="",
                    client_order_id=rescue_client_order_id,
                    min_shares=max(round(shares_needed, 6), 0.001),
                    fallback_price=attempt_price,
                )
                if reconciled is not None:
                    self._apply_rescue_buy_fill(
                        pos,
                        entry=entry,
                        fill_price=float(reconciled.get("average_fill_price") or attempt_price),
                        fill_size=float(reconciled.get("filled_size") or 0.0),
                        now_ts=now_ts,
                        source=str(reconciled.get("reconciled_source") or "buy_exception_reconcile"),
                    )
                    return
                logger.warning(
                    "BracketExecutor: rescue buy ambiguous/failure — pending reconciliation before retry  "
                    "asset={}  target_price={:.4f}  client_order_id={}  error={}  position_id={}",
                    pos.asset, attempt_price, rescue_client_order_id, exc, pos.position_id,
                )
                self._audit({
                    "type": "RESCUE_BUY_FAILED",
                    "position_id": pos.position_id,
                    "asset": pos.asset,
                    "target_price": attempt_price,
                    "shares_needed": round(shares_needed, 4),
                    "client_order_id": rescue_client_order_id,
                    "error": str(exc),
                    "execution_mode": self.execution_mode,
                    "ts": now_ts,
                    "ts_iso": datetime.utcnow().isoformat() + "+00:00",
                })
                return

            last_order_id = str(result.get("exchange_order_id") or "")
            fill_confirmed, fill_price, fill_payload = await self._confirm_follow_taker_fill(
                order_result=result,
                order_id=last_order_id,
                expected_size=shares_needed,
                fallback_price=attempt_price,
                allow_partial=True,
            )
            fill_size = self._reported_filled_size(fill_payload, shares_needed)
            last_status = self._normalized_status(fill_payload)

            if fill_confirmed and fill_size >= 1e-6:
                self._apply_rescue_buy_fill(
                    pos,
                    entry=entry,
                    fill_price=fill_price,
                    fill_size=fill_size,
                    now_ts=now_ts,
                    source="inline_result",
                )
                return

            self._clear_rescue_buy_pending(pos)
            if attempt_idx + 1 < len(rescue_attempt_prices):
                logger.info(
                    "BracketExecutor: rescue FAK zero fill at {:.4f} — retrying at {:.4f}  asset={}  position_id={}",
                    attempt_price,
                    rescue_attempt_prices[attempt_idx + 1],
                    pos.asset,
                    pos.position_id,
                )
                continue

        logger.warning(
            "BracketExecutor: rescue FAK not filled after bounded ladder  "
            "asset={}  status={}  target={:.4f}  position_id={}",
            pos.asset, last_status, last_target_price, pos.position_id,
        )
        self._audit({
            "type": "RESCUE_BUY_NOT_FILLED",
            "position_id": pos.position_id,
            "asset": pos.asset,
            "target_price": last_target_price,
            "shares_needed": round(shares_needed, 4),
            "status": last_status,
            "order_id": last_order_id,
            "attempt_prices": rescue_attempt_prices,
            "execution_mode": self.execution_mode,
            "ts": now_ts,
            "ts_iso": datetime.utcnow().isoformat() + "+00:00",
        })
        return

    async def _check_safe_y_emergency_rescue(
        self,
        pos: BracketPosition,
        yes_ask: float,
        no_ask: float,
        *,
        yes_bid: float = 0.0,
        no_bid: float = 0.0,
    ) -> None:
        """
        Emergency rescue for the narrow gap where safe_y was just reached within
        the 120s settlement window and the position collapses violently before
        P1 sells unlock.

        Trigger conditions (all must pass):
          1. safe_y_emergency_rescue_enabled=True in config
          2. safe_y reached (pos.safe_opposite_price > 0)
          3. Sells not yet available (pos.p1_sell_ready is False)
          4. No rescue already active (pos.rescue_triggered is False)
          5. No hard exit or early exit already active
          6. Collapse: peak_momentum_price - momentum_ask >= safe_y_emergency_collapse_cents
          7. Budget: opposite_ask <= (1.0 - entry) + safe_y_emergency_max_loss_per_share

        Places a single call to _place_phase2 which uses its own bounded attempt
        ladder (FOK/FOLLOW_TAKER with a small number of retries on no-match).
        This function itself is not retried from the outside — it is called once
        per tick and returns immediately, so there is no outer loop.  The inner
        _place_phase2 bounded ladder is intentional: a one-tick miss should not
        skip the emergency entirely.
        Audit type: SAFE_Y_EMERGENCY_RESCUE (distinct from RESCUE_BRACKET).
        """
        if not bool(getattr(self._cfg, "safe_y_emergency_rescue_enabled", False)):
            return
        if pos.safe_opposite_price <= 0:
            return  # safe_y not yet reached
        if pos.p1_sell_ready:
            return  # sells available — normal rescue/exit paths handle this
        if pos.rescue_triggered:
            return  # rescue already active
        if pos.hard_exit_reason or pos.early_exit_partial_reason:
            return
        if pos.phase != BracketPhase.PHASE1_FILLED:
            return

        entry = pos.p1_fill_price or pos.p1_price
        momentum_ask = yes_ask if pos.momentum_side == "YES" else no_ask
        opposite_ask = no_ask if pos.momentum_side == "YES" else yes_ask

        if entry <= 0 or momentum_ask <= 0 or opposite_ask <= 0:
            return
        if not pos.p2_token_id:
            return

        collapse_cents = float(
            getattr(self._cfg, "safe_y_emergency_collapse_cents", 0.12) or 0.12
        )
        max_loss_per_share = float(
            getattr(self._cfg, "safe_y_emergency_max_loss_per_share", 0.20) or 0.20
        )

        # Collapse check: momentum has crashed from its peak
        if pos.peak_momentum_price <= 0:
            return
        if pos.peak_momentum_price - momentum_ask < collapse_cents:
            return  # not a violent enough collapse

        # Budget check: buying opposite at current ask must not exceed loss limit
        budget_ceiling = (1.0 - entry) + max_loss_per_share
        if opposite_ask > budget_ceiling:
            return

        logger.info(
            "BracketExecutor: ⚠️ SAFE_Y_EMERGENCY_RESCUE — safe_y reached but sells locked, "
            "position collapsing  asset={}  entry={:.4f}  peak={:.4f}  now={:.4f}  "
            "collapse={:.4f}c  opposite_ask={:.4f}  budget_ceiling={:.4f}  "
            "safe_y={:.4f}  position_id={}",
            pos.asset,
            entry,
            pos.peak_momentum_price,
            momentum_ask,
            pos.peak_momentum_price - momentum_ask,
            opposite_ask,
            budget_ceiling,
            pos.safe_opposite_price,
            pos.position_id,
        )
        self._audit({
            "type": "SAFE_Y_EMERGENCY_RESCUE",
            "position_id": pos.position_id,
            "asset": pos.asset,
            "entry_price": round(entry, 6),
            "peak_momentum_price": round(pos.peak_momentum_price, 6),
            "momentum_ask": round(momentum_ask, 6),
            "collapse_cents": round(pos.peak_momentum_price - momentum_ask, 6),
            "opposite_ask": round(opposite_ask, 6),
            "budget_ceiling": round(budget_ceiling, 6),
            "safe_opposite_price": round(pos.safe_opposite_price, 6),
            "execution_mode": self.execution_mode,
            "ts": time.time(),
            "ts_iso": datetime.utcnow().isoformat() + "+00:00",
        })

        # Single call to _place_phase2 — uses its own bounded attempt ladder.
        # This function is not retried from the outside (called once per tick).
        await self._place_phase2(
            pos,
            opposite_ask,
            fok_ceiling=min(budget_ceiling, 0.99),
            attempt_context="SAFE_Y_EMERGENCY_RESCUE",
        )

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
        if self._runner_state_machine_enabled():
            return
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
            # Stop conditions are met — but don't cancel the resting P2 if we
            # can't sell P1 yet (settlement window still active).  Cancelling
            # the resting order while unable to sell leaves the position
            # completely unprotected: the P2 GTC might fill on a recovery that
            # happens after the 120-second window clears, locking the bracket.
            # (c24cd6a4 / 1acbf153: hard exit cancelled resting P2 at T=94s,
            # could not sell P1, position then exited via SHALLOW_REVERSAL at -$2.27/-$2.58.)
            if not pos.p1_sell_ready:
                return  # keep resting P2 alive — settlement window not cleared
            # Cancel resting order, then fall through to the normal hard exit sell.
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

        proven_runner_hard_exit_enabled = bool(
            getattr(self._cfg, "proven_runner_hard_exit_enabled", False)
        )
        proven_runner_confirm_seconds = float(
            getattr(self._cfg, "proven_runner_hard_exit_confirm_seconds", 0.0) or 0.0
        )
        proven_runner_catastrophic_stop = float(
            getattr(self._cfg, "proven_runner_hard_exit_catastrophic_stop", 0.0) or 0.0
        )
        if (
            proven_runner_hard_exit_enabled
            and not final_window_loss
            and stop_hit
            and self._is_proven_runner(pos, entry)
        ):
            proven_floor = self._proven_runner_floor(entry)
            if mark <= proven_floor and proven_runner_confirm_seconds > 0:
                catastrophic_runner_break = (
                    proven_runner_catastrophic_stop > 0
                    and mark <= proven_runner_catastrophic_stop
                )
                if not catastrophic_runner_break:
                    if pos.proven_runner_hard_exit_breach_at <= 0:
                        pos.proven_runner_hard_exit_breach_at = now_ts
                        logger.info(
                            "BracketExecutor: proven-runner hard-exit confirm started  "
                            "asset={}  mark={:.4f}  floor={:.4f}  confirm={:.1f}s  "
                            "position_id={}",
                            pos.asset,
                            mark,
                            proven_floor,
                            proven_runner_confirm_seconds,
                            pos.position_id,
                        )
                        return
                    breach_elapsed = now_ts - pos.proven_runner_hard_exit_breach_at
                    if breach_elapsed < proven_runner_confirm_seconds:
                        logger.info(
                            "BracketExecutor: proven-runner hard-exit deferred  "
                            "asset={}  mark={:.4f}  floor={:.4f}  elapsed={:.1f}s/{:.1f}s  "
                            "position_id={}",
                            pos.asset,
                            mark,
                            proven_floor,
                            breach_elapsed,
                            proven_runner_confirm_seconds,
                            pos.position_id,
                        )
                        return
                else:
                    pos.proven_runner_hard_exit_breach_at = 0.0
            else:
                pos.proven_runner_hard_exit_breach_at = 0.0
        else:
            pos.proven_runner_hard_exit_breach_at = 0.0

        if not (stop_hit or final_window_loss or pos.runner_sos_last_attempt_ts > 0):
            return

        # Sells are blocked until Polygon token settlement (~120s after fill).
        # Attempting a sell always fails with "not enough balance / allowance".
        # Instead: FAK buy the opposite side — USDC is always available.
        # This caps the loss to (entry + opposite_ask - 1.00) instead of riding
        # to near-zero.  stop_triggered=True bypasses the settlement_hedge kill
        # switch and buffer check — STOP_50C already confirmed we are losing.
        if not pos.p1_sell_ready:
            logger.info(
                "BracketExecutor: hard exit — sells locked, routing to opposite FAK buy  "
                "asset={}  mark={:.4f}  position_id={}",
                pos.asset, mark, pos.position_id,
            )
            await self._check_settlement_hedge(pos, yes_ask, no_ask, stop_triggered=True)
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
            "seconds_held": round(time.time() - (pos.p1_filled_at or pos.opened_at), 1),
            "seconds_to_window_close": round(pos.window_close_ts - time.time(), 1),
            "signal_lag_gap": pos.signal_lag_gap,
            "signal_chop_score": pos.signal_chop_score,
            "signal_asset_move_pct": round(pos.signal_asset_move_pct * 100, 5),
            "signal_minutes_remaining": pos.signal_minutes_remaining,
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

    # ── Phase 0: Early-failure hedge ─────────────────────────────────────

    async def _check_phase0_early_hedge(
        self,
        pos: BracketPosition,
        yes_ask: float,
        no_ask: float,
        *,
        yes_bid: float = 0.0,
        no_bid: float = 0.0,
    ) -> None:
        """
        Defend a clearly failing Phase 0 position before the late rescue zone.

        Agreed design:
          • no safe_y armed yet
          • the initial buy has clearly reversed against us
          • if sell-ready, try to sell the original side first
          • otherwise, use a bounded opposite-side taker path immediately

        This keeps the full runner path open (safe_y / ideal_y still own real
        winners), but stops obvious early losers from waiting for a 20c crash.
        """
        if self._runner_state_machine_enabled():
            return
        if pos.phase != BracketPhase.PHASE1_FILLED:
            return
        if pos.hard_exit_reason or pos.early_exit_partial_reason:
            return
        if pos.safe_opposite_price > 0:
            return
        if pos.rescue_triggered:
            return
        if not self._phase0_early_hedge_enabled():
            return

        entry = pos.p1_fill_price or pos.p1_price
        momentum_ask = yes_ask if pos.momentum_side == "YES" else no_ask
        opposite_ask = no_ask if pos.momentum_side == "YES" else yes_ask
        momentum_bid = yes_bid if pos.momentum_side == "YES" else no_bid
        if entry <= 0 or momentum_ask <= 0 or opposite_ask <= 0:
            return

        trigger_price = self._phase0_early_hedge_trigger_price(entry)
        if momentum_ask > trigger_price:
            return

        seconds_since_fill = time.time() - (pos.p1_filled_at or pos.opened_at)
        crossback_hold = float(getattr(self._cfg, "crossback_min_hold_seconds", 1.0) or 1.0)
        if seconds_since_fill < max(0.5, crossback_hold):
            return

        logger.info(
            "BracketExecutor: ▶ Phase 0 early hedge  asset={}  entry={:.4f}  "
            "trigger={:.4f}  now={:.4f}  opposite_now={:.4f}  sell_ready={}  position_id={}",
            pos.asset,
            entry,
            trigger_price,
            momentum_ask,
            opposite_ask,
            pos.p1_sell_ready,
            pos.position_id,
        )

        self._audit({
            "type": "PHASE0_EARLY_HEDGE_TRIGGERED",
            "position_id": pos.position_id,
            "asset": pos.asset,
            "entry_price": round(entry, 4),
            "trigger_price": round(trigger_price, 4),
            "momentum_price": round(momentum_ask, 4),
            "opposite_price": round(opposite_ask, 4),
            "sell_ready": pos.p1_sell_ready,
            "peak_momentum_price": round(pos.peak_momentum_price, 4),
            "execution_mode": self.execution_mode,
        })

        if pos.p1_sell_ready and momentum_bid > 0:
            self._record_reversal_snapshot(
                pos,
                momentum_price=momentum_ask,
                action="SELL_ORIGINAL",
                attempt_price=momentum_bid,
            )
            sold = await self._attempt_sell_exit(
                pos,
                momentum_bid,
                opposite_ask,
                trigger_type="PHASE0_EARLY",
            )
            if sold:
                pos.reversal_action_fill_price = round(
                    max(float(pos.hard_exit_fill_price or 0.0), 0.0), 6
                )
                return

        self._record_reversal_snapshot(
            pos,
            momentum_price=momentum_ask,
            action="FAK_BUY_OPPOSITE",
            attempt_price=opposite_ask,
        )
        normal_floor = self._phase0_early_hedge_budget_floor_per_share()
        disaster_floor = self._phase0_early_hedge_disaster_floor_per_share()
        outcome = await self._place_phase2(
            pos,
            y_price=opposite_ask,
            fok_ceiling=0.99,
            budget_min_floor_override=normal_floor,
            attempt_context="PHASE0_EARLY_HEDGE",
        )
        if (
            pos.phase == BracketPhase.PHASE1_FILLED
            and disaster_floor < normal_floor - 1e-9
            and outcome in {"BUDGET_BLOCKED", "NOT_FILLED"}
        ):
            logger.info(
                "BracketExecutor: Phase 0 early hedge escalating to disaster budget  "
                "asset={}  normal_floor={:.4f}  disaster_floor={:.4f}  position_id={}",
                pos.asset,
                normal_floor,
                disaster_floor,
                pos.position_id,
            )
            self._audit({
                "type": "PHASE0_EARLY_HEDGE_ESCALATED",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "entry_price": round(entry, 4),
                "momentum_price": round(momentum_ask, 4),
                "opposite_price": round(opposite_ask, 4),
                "normal_floor_per_share": round(normal_floor, 4),
                "disaster_floor_per_share": round(disaster_floor, 4),
                "prior_outcome": outcome,
                "execution_mode": self.execution_mode,
            })
            await self._place_phase2(
                pos,
                y_price=opposite_ask,
                fok_ceiling=0.99,
                budget_min_floor_override=disaster_floor,
                attempt_context="PHASE0_EARLY_HEDGE_DISASTER",
            )

    # ── Layer 1: Shallow reversal sell ───────────────────────────────────

    # ── Runner proof-line state machine ──────────────────────────────────

    _RUNNER_BALANCE_RE = re.compile(r"balance:\s*(\d+)")

    async def _sell_with_balance_retry(
        self,
        pos: BracketPosition,
        yes_ask: float,
        no_ask: float,
        yes_bid: float,
        no_bid: float,
    ) -> str:
        """
        Attempt to sell the runner P1 position with on-chain balance discovery.

        Returns one of:
          "filled"   — sell confirmed, position fully closed
          "partial"  — sell confirmed, but residual shares remain
          "locked"   — balance=0, tokens not yet on-chain; caller should wait (use cooldown)
          "fok_miss" — FOK no-fill, thin book; caller should retry immediately (no cooldown)
          "error"    — unexpected error; caller uses cooldown

        Logic:
          1. Attempt sell at pos.p1_shares.
          2. On 'not enough balance' with balance == 0  → return "locked"
          3. On 'not enough balance' with balance > 0   → retry immediately with
             balance / 1_000_000 shares (rounding artefact between fill and credit).
          4. On 'invalid amounts' (dust < min order)    → return "locked", keep waiting.
          5. On FOK no-match / thin book                → return "fok_miss" (no cooldown)
          6. On confirmed fill → book realized PnL and either close fully or
             reduce residual shares for another retry.

        Never brackets. Never hedges.
        """
        momentum_side = getattr(pos, "momentum_side", "YES")
        sell_token_id = pos.p1_token_id  # token we hold

        requested_size = pos.p1_shares or 0.0
        if requested_size <= 0:
            return "error"

        async def _do_sell(size: float) -> str:
            try:
                if pos.runner_sell_first_attempt_ts <= 0:
                    pos.runner_sell_first_attempt_ts = time.time()
                visible_size = await self._available_token_position_shares(sell_token_id)
                sell_size = size
                if visible_size is not None:
                    if visible_size <= 0.0:
                        logger.debug(
                            "BracketExecutor: RUNNER_SELL_LOCKED  visible=0  asset={}  position_id={}",
                            pos.asset, pos.position_id,
                        )
                        return "locked"
                    if visible_size > 0.01 + self._VISIBLE_BALANCE_SAFETY_BUFFER_SHARES:
                        visible_size = round(
                            max(0.0, visible_size - self._VISIBLE_BALANCE_SAFETY_BUFFER_SHARES),
                            6,
                        )
                    sell_size = min(sell_size, visible_size)

                if sell_size < 0.01:
                    logger.debug(
                        "BracketExecutor: RUNNER_SELL_DUST  size={:.6f}  asset={}  position_id={}",
                        sell_size, pos.asset, pos.position_id,
                    )
                    return "locked"

                filled_size, fill_price, _remaining = await self._sweep_book_sell(
                    token_id=sell_token_id,
                    shares=sell_size,
                    position_id=pos.position_id,
                    asset=pos.asset,
                    client_order_id_prefix=f"{pos.position_id}-runner-sos",
                    dust_shares=max(float(getattr(self._cfg, "hard_exit_dust_shares", 0.25) or 0.25), 0.01),
                    fallback_floor=max(0.01, round(((yes_bid if momentum_side == "YES" else no_bid) or 0.01) - 0.15, 2)),
                )
                if filled_size <= 1e-6:
                    logger.info(
                        "BracketExecutor: RUNNER_SELL_FOK_MISS  size={:.4f}  asset={}  position_id={}",
                        sell_size, pos.asset, pos.position_id,
                    )
                    return "fok_miss"

                now_ts = time.time()
                entry = pos.p1_fill_price or pos.p1_price
                entry_cost = entry * (1.0 + taker_fee(entry, category="crypto price"))
                exit_proceeds = fill_price * (1.0 - taker_fee(fill_price, category="crypto price"))
                realized = round((exit_proceeds - entry_cost) * filled_size, 4)
                total_before = float(pos.p1_shares or 0.0)
                true_remaining = round(max(0.0, total_before - filled_size), 6)
                prior_exit_shares = float(pos.hard_exit_filled_shares or 0.0)
                prior_exit_notional = float(pos.hard_exit_fill_price or 0.0) * prior_exit_shares
                total_exit_shares = round(prior_exit_shares + filled_size, 6)
                weighted_exit_notional = prior_exit_notional + (fill_price * filled_size)

                logger.info(
                    "BracketExecutor: RUNNER_SELL_MATCHED  filled={:.4f}  "
                    "price={:.4f}  asset={}  position_id={}",
                    filled_size, fill_price, pos.asset, pos.position_id,
                )

                pos.p1_sell_ready = True
                pos.p1_sell_ready_secs = round(now_ts - pos.p1_filled_at, 1)
                pos.actual_pnl_usd = round(float(pos.actual_pnl_usd or 0.0) + realized, 4)
                pos.hard_exit_attempted = True
                pos.hard_exit_filled_shares = total_exit_shares
                if total_exit_shares > 1e-6:
                    pos.hard_exit_fill_price = round(weighted_exit_notional / total_exit_shares, 6)

                if true_remaining <= max(float(getattr(self._cfg, "hard_exit_dust_shares", 0.25) or 0.25), 0.01) + 1e-6:
                    pos.runner_sos_triggered = True
                    pos.runner_sell_filled_at = now_ts
                    pos.hard_exit_reason = f"RUNNER_SELL_MATCHED@{pos.hard_exit_fill_price:.4f}"
                    pos.phase = BracketPhase.HARD_EXITED
                    pos.closed_at = now_ts
                    pos.p1_shares = 0.0
                    return "filled"

                pos.p1_shares = true_remaining
                logger.info(
                    "BracketExecutor: RUNNER_SELL_PARTIAL  remaining={:.4f}  "
                    "asset={}  position_id={}",
                    true_remaining, pos.asset, pos.position_id,
                )
                return "partial"

            except Exception as exc:
                err = str(exc)
                m = self._RUNNER_BALANCE_RE.search(err)
                if m:
                    on_chain = int(m.group(1))
                    if on_chain == 0:
                        logger.debug(
                            "BracketExecutor: RUNNER_SELL_LOCKED  balance=0  "
                            "asset={}  position_id={}",
                            pos.asset, pos.position_id,
                        )
                        return "locked"
                    adjusted = on_chain / 1_000_000
                    if adjusted < 0.01:
                        logger.debug(
                            "BracketExecutor: RUNNER_SELL_DUST  balance={:.6f}  "
                            "asset={}  position_id={}",
                            adjusted, pos.asset, pos.position_id,
                        )
                        return "locked"
                    logger.info(
                        "BracketExecutor: RUNNER_SELL_BALANCE_ADJUST  "
                        "requested={:.4f}  available={:.4f}  "
                        "asset={}  position_id={}",
                        size, adjusted, pos.asset, pos.position_id,
                    )
                    return await _do_sell(adjusted)

                logger.info(
                    "BracketExecutor: RUNNER_SELL_ERROR  err={}  "
                    "asset={}  position_id={}",
                    err[:200], pos.asset, pos.position_id,
                )
                return "error"

        return await _do_sell(requested_size)

    async def _check_runner_stop_loss_resting(
        self,
        pos: BracketPosition,
        yes_bid: float,
        no_bid: float,
        yes_ask: float,
        no_ask: float,
        *,
        stop_price: float,
    ) -> bool:
        """
        Runner-only armed resting stop sell.

        When mark nears the runner stop, post a GTC sell at the stop price so the
        order is already sitting on the book if the market trades through it.
        Cancel it on recovery. Returns True when a resting order is live and
        owned by this path, so outer logic can skip legacy exit layers.
        """
        if pos.phase != BracketPhase.PHASE1_FILLED:
            return False
        if pos.runner_sos_triggered or pos.hard_exit_reason:
            return False

        arm_cents = float(getattr(self._cfg, "runner_stop_loss_resting_arm_cents", 0.0) or 0.0)
        if not bool(getattr(self._cfg, "runner_stop_loss_resting_enabled", False)):
            return False
        if arm_cents <= 0.0:
            return False
        resting_min_shares = float(
            getattr(self._cfg, "runner_stop_loss_resting_min_shares", 0.0) or 0.0
        )
        effective_runner_shares = float(pos.p1_initial_shares or pos.p1_shares or 0.0)
        if resting_min_shares > 0.0 and effective_runner_shares + 1e-9 < resting_min_shares:
            return False

        sellable_bid = yes_bid if pos.momentum_side == "YES" else no_bid
        ask_fb = yes_ask if pos.momentum_side == "YES" else no_ask
        mark = sellable_bid if sellable_bid > 0 else ask_fb
        if mark <= 0:
            return False

        arm_price = round(min(0.99, stop_price + arm_cents), 4)
        recovery_cents = float(
            getattr(self._cfg, "runner_stop_loss_resting_recovery_cents", arm_cents + 0.02) or (arm_cents + 0.02)
        )
        recovery_price = round(min(0.99, stop_price + recovery_cents), 4)

        if pos.stop_loss_resting_order_id:
            if mark >= recovery_price:
                logger.info(
                    "BracketExecutor: RUNNER_STOP_RESTING_CANCELLED — price recovered  "
                    "asset={}  mark={:.4f}  recovery_price={:.4f}  order_id={}  position_id={}",
                    pos.asset, mark, recovery_price, pos.stop_loss_resting_order_id, pos.position_id,
                )
                await self._cancel_order(pos.stop_loss_resting_order_id, pos, "runner_recovery")
                pos.stop_loss_resting_order_id = ""
                pos.stop_loss_resting_price = 0.0
                pos.stop_loss_resting_posted_at = 0.0
                self._audit({
                    "type": "RUNNER_STOP_RESTING_CANCELLED",
                    "position_id": pos.position_id,
                    "asset": pos.asset,
                    "mark": round(mark, 4),
                    "recovery_price": recovery_price,
                    "ts": time.time(),
                    "ts_iso": datetime.utcnow().isoformat() + "+00:00",
                })
                return False
            return True

        if mark > arm_price:
            return False
        if mark <= stop_price:
            return False

        ensure_allowance = getattr(self._client, "ensure_token_sell_allowance", None)
        if callable(ensure_allowance):
            try:
                await ensure_allowance(pos.p1_token_id)
            except Exception as exc:
                logger.warning(
                    "BracketExecutor: runner resting stop allowance refresh failed — proceeding anyway  "
                    "asset={}  token={}  error={}  position_id={}",
                    pos.asset, pos.p1_token_id, exc, pos.position_id,
                )

        visible_size = await self._available_token_position_shares(pos.p1_token_id)
        resting_size = float(pos.p1_shares or 0.0)
        if visible_size is not None:
            if visible_size <= 0.0:
                return False
            if visible_size > 0.01 + self._VISIBLE_BALANCE_SAFETY_BUFFER_SHARES:
                visible_size = round(
                    max(0.0, visible_size - self._VISIBLE_BALANCE_SAFETY_BUFFER_SHARES),
                    6,
                )
            resting_size = min(resting_size, visible_size)

        if resting_size < 0.01:
            return False

        logger.info(
            "BracketExecutor: RUNNER_STOP_RESTING_POST  asset={}  mark={:.4f}  "
            "arm_price={:.4f}  stop_price={:.4f}  shares={:.4f}  position_id={}",
            pos.asset, mark, arm_price, stop_price, resting_size, pos.position_id,
        )
        if pos.runner_sell_first_attempt_ts <= 0:
            pos.runner_sell_first_attempt_ts = time.time()

        async def _post_resting(size: float) -> dict:
            return await self._client.place_sell_order(
                token_id=pos.p1_token_id,
                price=stop_price,
                size=size,
                entry_style="GTC",
                client_order_id=f"{pos.position_id}-runner-stop-resting",
                refresh_allowance=False,
            )

        try:
            result = await _post_resting(resting_size)
        except Exception as exc:
            err_text = str(exc)
            balance_match = self._RUNNER_BALANCE_RE.search(err_text)
            if balance_match:
                available = round(int(balance_match.group(1)) / 1_000_000, 6)
                # Post slightly below the reported spendable size so the retry
                # is less likely to bounce on tiny balance-accounting jitter.
                adjusted = round(max(0.0, available - 0.0005), 6)
                if adjusted >= 0.01:
                    logger.info(
                        "BracketExecutor: RUNNER_STOP_RESTING_BALANCE_ADJUST  "
                        "requested={:.6f}  available={:.6f}  adjusted={:.6f}  "
                        "price={:.4f}  position_id={}",
                        resting_size, available, adjusted, stop_price, pos.position_id,
                    )
                    try:
                        result = await _post_resting(adjusted)
                        resting_size = adjusted
                    except Exception as retry_exc:
                        exc = retry_exc
                        err_text = str(retry_exc)
                else:
                    err_text = str(exc)
            if 'result' not in locals():
                logger.error(
                    "BracketExecutor: RUNNER_STOP_RESTING_FAILED  asset={}  "
                    "price={:.4f}  error={}  position_id={}",
                    pos.asset, stop_price, err_text, pos.position_id,
                )
                self._audit({
                    "type": "RUNNER_STOP_RESTING_FAILED",
                    "position_id": pos.position_id,
                    "asset": pos.asset,
                    "attempted_price": stop_price,
                    "error": err_text,
                    "ts": time.time(),
                    "ts_iso": datetime.utcnow().isoformat() + "+00:00",
                })
                return False

        order_id = str(result.get("exchange_order_id") or "")
        pos.stop_loss_resting_order_id = order_id
        pos.stop_loss_resting_price = stop_price
        pos.stop_loss_resting_posted_at = time.time()
        self._audit({
            "type": "RUNNER_STOP_RESTING_POSTED",
            "position_id": pos.position_id,
            "asset": pos.asset,
            "order_id": order_id,
            "stop_price": stop_price,
            "arm_price": arm_price,
            "recovery_price": recovery_price,
            "mark": round(mark, 4),
            "shares": resting_size,
            "entry_price": round(pos.p1_fill_price or pos.p1_price, 4),
            "ts": time.time(),
            "ts_iso": datetime.utcnow().isoformat() + "+00:00",
        })
        return True

    async def _poll_runner_stop_loss_resting(self, pos: BracketPosition) -> bool:
        """Poll runner resting stop-loss sell; return True while a live order still owns the exit."""
        order_id = pos.stop_loss_resting_order_id
        if not order_id:
            return False

        try:
            payload = await self._client.get_order_status(order_id)
        except Exception as exc:
            logger.warning(
                "BracketExecutor: runner resting stop poll failed  asset={}  "
                "order_id={}  error={}  position_id={}",
                pos.asset, order_id, exc, pos.position_id,
            )
            return True

        status = self._normalized_status(payload)
        filled_size = float(payload.get("filled_size") or 0.0)
        avg_price = float(payload.get("average_fill_price") or 0.0) or pos.stop_loss_resting_price
        remaining_exchange = float(payload.get("remaining_size") or 0.0)
        prior_shares = float(pos.p1_shares or 0.0)
        dust = max(float(getattr(self._cfg, "hard_exit_dust_shares", 0.25) or 0.25), 0.01)

        fully_filled = (
            status in {"FILLED", "MATCHED"}
            or (filled_size > 0 and filled_size >= prior_shares - dust)
        )
        partial = filled_size > 1e-6 and not fully_filled
        cancelled = status in {"CANCELLED", "EXPIRED", "FAILED"}

        if fully_filled or partial:
            entry = pos.p1_fill_price or pos.p1_price
            entry_cost = entry * (1.0 + taker_fee(entry, category="crypto price"))
            exit_proceeds = avg_price * (1.0 - taker_fee(avg_price, category="crypto price"))
            realized = round((exit_proceeds - entry_cost) * filled_size, 4)
            total_before = float(pos.p1_shares or 0.0)
            true_remaining = round(max(0.0, total_before - filled_size), 6)
            if remaining_exchange > 0:
                true_remaining = min(true_remaining, round(max(remaining_exchange, 0.0), 6))
            prior_exit_shares = float(pos.hard_exit_filled_shares or 0.0)
            prior_exit_notional = float(pos.hard_exit_fill_price or 0.0) * prior_exit_shares
            total_exit_shares = round(prior_exit_shares + filled_size, 6)
            weighted_exit_notional = prior_exit_notional + (avg_price * filled_size)

            pos.p1_sell_ready = True
            pos.p1_sell_ready_secs = round(time.time() - pos.p1_filled_at, 1)
            pos.actual_pnl_usd = round(float(pos.actual_pnl_usd or 0.0) + realized, 4)
            pos.hard_exit_attempted = True
            pos.hard_exit_filled_shares = total_exit_shares
            if total_exit_shares > 1e-6:
                pos.hard_exit_fill_price = round(weighted_exit_notional / total_exit_shares, 6)

            pos.stop_loss_resting_order_id = ""
            pos.stop_loss_resting_price = 0.0
            pos.stop_loss_resting_posted_at = 0.0

            if true_remaining <= dust + 1e-6:
                pos.runner_sos_triggered = True
                pos.runner_sell_filled_at = time.time()
                if pos.runner_sos_triggered_at <= 0:
                    pos.runner_sos_triggered_at = pos.runner_sell_filled_at
                if not pos.runner_sos_reason:
                    pos.runner_sos_reason = "DYNAMIC_STOP_SOS"
                pos.hard_exit_reason = f"RUNNER_STOP_RESTING@{pos.hard_exit_fill_price:.4f}"
                pos.phase = BracketPhase.HARD_EXITED
                pos.closed_at = pos.runner_sell_filled_at
                pos.p1_shares = 0.0
            else:
                pos.p1_shares = true_remaining
                logger.info(
                    "BracketExecutor: RUNNER_STOP_RESTING_PARTIAL  remaining={:.4f}  "
                    "asset={}  position_id={}",
                    true_remaining, pos.asset, pos.position_id,
                )
            self._audit({
                "type": "RUNNER_STOP_RESTING_FILLED" if fully_filled else "RUNNER_STOP_RESTING_PARTIAL",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "fill_price": round(avg_price, 4),
                "shares": filled_size,
                "remaining_shares": float(pos.p1_shares or 0.0),
                "actual_pnl_usd": pos.actual_pnl_usd,
                "ts": time.time(),
                "ts_iso": datetime.utcnow().isoformat() + "+00:00",
            })
            return False

        if cancelled:
            pos.stop_loss_resting_order_id = ""
            pos.stop_loss_resting_price = 0.0
            pos.stop_loss_resting_posted_at = 0.0
            return False

        return True

    async def _runner_sos_buy_opposite(
        self,
        pos: BracketPosition,
        yes_bid: float,
        no_bid: float,
        yes_ask: float,
        no_ask: float,
        *,
        reason: str,
    ) -> None:
        """
        SOS exit for the runner state machine.

        Always attempts a sell — never brackets or hedges.

        Sell is attempted via _sell_with_balance_retry():
          - If tokens not yet on-chain (balance=0): returns False, we retry next tick
          - If balance partially credited: retries immediately with adjusted size
          - If FOK no-match (thin book): increments attempt counter

        runner_sos_triggered = True only when sell COMPLETES (set inside
        _sell_with_balance_retry on confirmed fill).
        """
        if pos.runner_sos_triggered:
            return
        if pos.hard_exit_reason:
            return
        if pos.phase != BracketPhase.PHASE1_FILLED:
            return

        now_ts = time.time()
        _sos_cooldown = 0.25
        if now_ts - pos.runner_sos_last_attempt_ts < _sos_cooldown:
            return  # cooldown between retry attempts
        pos.runner_sos_last_attempt_ts = now_ts
        if pos.runner_sos_triggered_at <= 0:
            pos.runner_sos_triggered_at = now_ts
            pos.runner_sos_reason = reason

        pos.runner_sos_sell_attempts += 1
        logger.info(
            "BracketExecutor: RUNNER_SOS  reason={}  attempt={}  "
            "asset={}  position_id={}",
            reason, pos.runner_sos_sell_attempts, pos.asset, pos.position_id,
        )

        sell_result = await self._sell_with_balance_retry(
            pos, yes_ask, no_ask, yes_bid=yes_bid, no_bid=no_bid,
        )

        # No-fill or partial = retry again on the next tick until closed.
        if sell_result in {"fok_miss", "partial"}:
            pos.runner_sos_last_attempt_ts = 0.0

    async def _check_runner_state_machine(
        self,
        pos: BracketPosition,
        yes_bid: float,
        no_bid: float,
        yes_ask: float,
        no_ask: float,
    ) -> None:
        """
        Proof-line state machine for the runner profile.

        State:
          Pre-proof  → no ordinary clipping; only dynamic stop-loss floor applies
          Proved     → let it run; only catastrophic giveback protection on outsized winners
          Always     → dynamic stop = entry - runner_stop_loss_cents

        Only active when runner_proof_threshold_cents > 0 (safe default = disabled).
        """
        proof_threshold = float(getattr(self._cfg, "runner_proof_threshold_cents", 0.0) or 0.0)
        if proof_threshold <= 0:
            return
        if pos.phase != BracketPhase.PHASE1_FILLED:
            return
        if pos.runner_sos_triggered or pos.hard_exit_reason:
            return

        entry = pos.p1_fill_price or pos.p1_price
        if entry <= 0:
            return

        # Set proof price once after fill
        if pos.runner_proof_price <= 0:
            pos.runner_proof_price = round(entry + proof_threshold, 4)

        # Current mark: prefer bid (executable sell price), fall back to ask
        mark = yes_bid if pos.momentum_side == "YES" else no_bid
        if mark <= 0:
            mark = yes_ask if pos.momentum_side == "YES" else no_ask
        if mark <= 0:
            return

        # Update proof status
        if not pos.runner_proved and mark >= pos.runner_proof_price:
            pos.runner_proved = True
            logger.info(
                "BracketExecutor: RUNNER_PROVED  asset={}  mark={:.4f}  "
                "proof_price={:.4f}  entry={:.4f}  position_id={}",
                pos.asset, mark, pos.runner_proof_price, entry, pos.position_id,
            )

        catastrophic_enabled = bool(
            getattr(self._cfg, "runner_catastrophic_giveback_enabled", False)
        )
        if catastrophic_enabled and pos.runner_proved and pos.peak_momentum_price > 0:
            min_favourable = float(
                getattr(self._cfg, "runner_catastrophic_min_favorable_cents", 0.0) or 0.0
            )
            giveback = float(
                getattr(self._cfg, "runner_catastrophic_giveback_cents", 0.0) or 0.0
            )
            proof_buffer = float(
                getattr(self._cfg, "runner_catastrophic_proof_buffer_cents", 0.0) or 0.0
            )
            favourable_move = pos.peak_momentum_price - entry
            drop_from_peak = pos.peak_momentum_price - mark
            catastrophic_trigger_price = round(
                min(0.99, pos.runner_proof_price + proof_buffer),
                4,
            )
            if (
                favourable_move >= min_favourable
                and drop_from_peak >= giveback
                and mark <= catastrophic_trigger_price
            ):
                logger.info(
                    "BracketExecutor: RUNNER_CATASTROPHIC_GIVEBACK  asset={}  "
                    "entry={:.4f}  peak={:.4f}  mark={:.4f}  favourable={:.4f}  "
                    "drop={:.4f}  trigger_price={:.4f}  position_id={}",
                    pos.asset,
                    entry,
                    pos.peak_momentum_price,
                    mark,
                    favourable_move,
                    drop_from_peak,
                    catastrophic_trigger_price,
                    pos.position_id,
                )
                await self._runner_sos_buy_opposite(
                    pos,
                    yes_bid,
                    no_bid,
                    yes_ask,
                    no_ask,
                    reason="CATASTROPHIC_GIVEBACK_SOS",
                )
                return

        stop_loss_cents = float(getattr(self._cfg, "runner_stop_loss_cents", 0.0) or 0.0)
        stop_grace_secs = float(getattr(self._cfg, "runner_stop_loss_grace_seconds", 0.0) or 0.0)
        held_secs = max(time.time() - (pos.p1_filled_at or pos.opened_at), 0.0)

        # 1. Dynamic stop-loss floor — applies both pre-proof and post-proof.
        if stop_loss_cents > 0:
            stop_price = round(max(entry - stop_loss_cents, 0.01), 4)
            arm_cents = float(getattr(self._cfg, "runner_stop_loss_resting_arm_cents", 0.0) or 0.0)
            recovery_cents = float(
                getattr(self._cfg, "runner_stop_loss_resting_recovery_cents", arm_cents + 0.02) or (arm_cents + 0.02)
            )
            recovery_price = round(min(0.99, stop_price + recovery_cents), 4)
            if pos.stop_loss_resting_order_id:
                still_owned = await self._poll_runner_stop_loss_resting(pos)
                if pos.phase != BracketPhase.PHASE1_FILLED:
                    return
                if still_owned:
                    if mark >= recovery_price:
                        logger.info(
                            "BracketExecutor: RUNNER_STOP_RESTING_CANCELLED — price recovered  "
                            "asset={}  mark={:.4f}  recovery_price={:.4f}  order_id={}  position_id={}",
                            pos.asset, mark, recovery_price, pos.stop_loss_resting_order_id, pos.position_id,
                        )
                        await self._cancel_order(pos.stop_loss_resting_order_id, pos, "runner_recovery")
                        pos.stop_loss_resting_order_id = ""
                        pos.stop_loss_resting_price = 0.0
                        pos.stop_loss_resting_posted_at = 0.0
                    else:
                        max_wait = float(
                            getattr(self._cfg, "runner_stop_loss_resting_max_wait_seconds", 0.0) or 0.0
                        )
                        if (
                            mark <= stop_price
                            and max_wait > 0.0
                            and pos.stop_loss_resting_posted_at > 0.0
                            and time.time() - pos.stop_loss_resting_posted_at >= max_wait
                        ):
                            logger.info(
                                "BracketExecutor: RUNNER_STOP_RESTING_ESCALATE  asset={}  "
                                "mark={:.4f}  stop_price={:.4f}  waited={:.1f}s  position_id={}",
                                pos.asset,
                                mark,
                                stop_price,
                                time.time() - pos.stop_loss_resting_posted_at,
                                pos.position_id,
                            )
                            await self._cancel_order(pos.stop_loss_resting_order_id, pos, "runner_stop_escalate")
                            pos.stop_loss_resting_order_id = ""
                            pos.stop_loss_resting_price = 0.0
                            pos.stop_loss_resting_posted_at = 0.0
                        else:
                            return

            resting_owned = await self._check_runner_stop_loss_resting(
                pos, yes_bid, no_bid, yes_ask, no_ask, stop_price=stop_price
            )
            if pos.phase != BracketPhase.PHASE1_FILLED:
                return
            if resting_owned:
                return

            grace_active = (
                held_secs < stop_grace_secs
                and mark > max(stop_price - 0.03, 0.01)
            )
            if mark <= stop_price and not grace_active:
                await self._runner_sos_buy_opposite(
                    pos, yes_bid, no_bid, yes_ask, no_ask, reason="DYNAMIC_STOP_SOS"
                )
                return
        else:
            hard_floor = float(getattr(self._cfg, "hard_exit_stop_price", 0.50) or 0.50)
            if mark <= hard_floor:
                await self._runner_sos_buy_opposite(
                    pos, yes_bid, no_bid, yes_ask, no_ask, reason="HARD_FLOOR_SOS"
                )
                return

        if not pos.runner_proved:
            # Backward-compatible pre-proof defense for profiles that enable the
            # runner state machine but do not set runner_stop_loss_cents.
            if stop_loss_cents <= 0:
                defense_cents = float(
                    getattr(self._cfg, "runner_pre_proof_defense_cents", 0.05) or 0.05
                )
                defense_price = round(entry - defense_cents, 4)
                if mark <= defense_price:
                    await self._runner_sos_buy_opposite(
                        pos, yes_bid, no_bid, yes_ask, no_ask, reason="PRE_PROOF_DEFENSE"
                    )

    async def _check_runner_profit_lock(
        self,
        pos: BracketPosition,
        yes_ask: float,
        no_ask: float,
        *,
        yes_bid: float = 0.0,
        no_bid: float = 0.0,
    ) -> None:
        """
        Protect strong runners that never armed Phase 2.

        This is intentionally narrower than a generic trailing stop:
          - only after Polygon settlement clears (sell-ready)
          - only when Phase 2 never armed (safe_opposite_price == 0)
          - only after a meaningful favourable excursion from entry
          - only after a meaningful giveback from the post-fill peak

        It plugs the gap where a trade runs well, never reaches safe_y, then
        round-trips all the way into the hard exit.
        """
        if pos.phase != BracketPhase.PHASE1_FILLED:
            return
        if pos.hard_exit_reason or pos.early_exit_partial_reason:
            return
        if not bool(getattr(self._cfg, "runner_profit_lock_enabled", False)):
            return
        if pos.safe_opposite_price > 0:
            return
        if not pos.p1_sell_ready:
            return

        entry = pos.p1_fill_price or pos.p1_price
        momentum_ask = yes_ask if pos.momentum_side == "YES" else no_ask
        if entry <= 0 or momentum_ask <= 0 or pos.peak_momentum_price <= 0:
            return

        min_favourable = float(
            getattr(self._cfg, "runner_profit_lock_min_favorable_cents", 0.08) or 0.08
        )
        giveback = float(
            getattr(self._cfg, "runner_profit_lock_giveback_cents", 0.04) or 0.04
        )
        favourable_move = pos.peak_momentum_price - entry
        drop_from_peak = pos.peak_momentum_price - momentum_ask

        if favourable_move < min_favourable:
            return
        if drop_from_peak < giveback:
            return

        if momentum_ask >= self._proven_runner_floor(entry):
            logger.info(
                "BracketExecutor: runner profit-lock suppressed — proven runner still "
                "above floor  asset={}  entry={:.4f}  peak={:.4f}  now={:.4f}  "
                "floor={:.4f}  position_id={}",
                pos.asset,
                entry,
                pos.peak_momentum_price,
                momentum_ask,
                self._proven_runner_floor(entry),
                pos.position_id,
            )
            return

        sellable_bid = yes_bid if pos.momentum_side == "YES" else no_bid
        start_price = round(sellable_bid if sellable_bid > 0 else max(0.01, momentum_ask - 0.02), 2)

        logger.info(
            "BracketExecutor: ▶ Runner profit-lock  asset={}  entry={:.4f}  "
            "peak={:.4f}  now={:.4f}  favourable={:.4f}  giveback={:.4f}  "
            "start_price={:.4f}  position_id={}",
            pos.asset,
            entry,
            pos.peak_momentum_price,
            momentum_ask,
            favourable_move,
            drop_from_peak,
            start_price,
            pos.position_id,
        )

        ensure_allowance = getattr(self._client, "ensure_token_sell_allowance", None)
        if callable(ensure_allowance):
            try:
                await ensure_allowance(pos.p1_token_id)
            except Exception as exc:
                logger.warning(
                    "BracketExecutor: runner profit-lock allowance refresh failed — "
                    "proceeding anyway  asset={}  token={}  error={}  position_id={}",
                    pos.asset, pos.p1_token_id, exc, pos.position_id,
                )

        dust_shares = float(getattr(self._cfg, "hard_exit_dust_shares", 0.5))

        filled_shares, fill_price_avg, remaining_shares = await self._sweep_book_sell(
            token_id=pos.p1_token_id,
            shares=pos.p1_shares,
            position_id=pos.position_id,
            asset=pos.asset,
            client_order_id_prefix=f"{pos.position_id}-rpl",
            dust_shares=dust_shares,
            fallback_floor=round(max(0.01, start_price - 0.05), 2),
            refresh_allowance=False,
        )

        if filled_shares > 0:
            fill_price = fill_price_avg
            entry_cost = entry * (1.0 + taker_fee(entry, category="crypto price"))
            exit_proceeds = fill_price * (1.0 - taker_fee(fill_price, category="crypto price"))
            pnl = round((exit_proceeds - entry_cost) * filled_shares, 4)
            pos.hard_exit_filled_shares = filled_shares
            pos.hard_exit_fill_price = fill_price
            pos.actual_pnl_usd = pnl
            if remaining_shares <= dust_shares + 1e-6:
                pos.phase = BracketPhase.HARD_EXITED
                pos.hard_exit_reason = "RUNNER_PROFIT_LOCK"
                pos.p1_shares = 0.0
                pos.closed_at = time.time()
            else:
                pos.p1_shares = remaining_shares
                pos.early_exit_partial_reason = "RUNNER_PROFIT_LOCK_PARTIAL"
                logger.info(
                    "BracketExecutor: runner profit-lock partial fill — hard exit handles "
                    "remaining  asset={}  filled={:.3f}  remaining={:.3f}  position_id={}",
                    pos.asset, filled_shares, remaining_shares, pos.position_id,
                )
            self._audit({
                "type": "RUNNER_PROFIT_LOCK",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "entry_price": entry,
                "peak_momentum_price": round(pos.peak_momentum_price, 4),
                "momentum_price_at_exit": round(momentum_ask, 4),
                "favourable_move": round(favourable_move, 4),
                "drop_from_peak": round(drop_from_peak, 4),
                "fill_price": fill_price,
                "shares": filled_shares,
                "remaining_shares": remaining_shares,
                "actual_pnl_usd": pnl,
                "seconds_held": round(time.time() - (pos.p1_filled_at or pos.opened_at), 1),
                "seconds_to_window_close": round(pos.window_close_ts - time.time(), 1),
                "signal_lag_gap": pos.signal_lag_gap,
                "signal_chop_score": pos.signal_chop_score,
                "signal_asset_move_pct": round(pos.signal_asset_move_pct * 100, 5),
                "signal_minutes_remaining": pos.signal_minutes_remaining,
                "execution_mode": self.execution_mode,
            })
            logger.info(
                "BracketExecutor: ✅ Runner profit-lock filled  asset={}  "
                "fill={:.4f}  entry={:.4f}  pnl={:.4f}  position_id={}",
                pos.asset, fill_price, entry, pnl, pos.position_id,
            )
        else:
            logger.warning(
                "BracketExecutor: runner profit-lock ALL ATTEMPTS FAILED — "
                "hard exit remains as backstop  asset={}  position_id={}",
                pos.asset, pos.position_id,
            )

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
        if pos.phase != BracketPhase.PHASE1_FILLED:
            return
        if pos.hard_exit_reason or pos.early_exit_partial_reason:
            return
        # Only fires when armed (price moved our way) but NOT tightened (shallow move)
        if pos.safe_opposite_price <= 0:
            return
        if pos.phase2_tightened:
            return
        # Block sells until Polygon token settlement is confirmed.
        if not pos.p1_sell_ready:
            return
        # When phase2_harvest_enabled=False, _update_phase2_markers runs unconditionally
        # and sets safe_opposite_price for ALL survivors.  Shallow reversal sell must
        # be explicitly gated off so it doesn't fire for runner-profile positions.
        if not bool(getattr(self._cfg, "phase2_harvest_enabled", True)):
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
            refresh_allowance=False,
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
                "seconds_held": round(time.time() - (pos.p1_filled_at or pos.opened_at), 1),
                "seconds_to_window_close": round(pos.window_close_ts - time.time(), 1),
                "signal_lag_gap": pos.signal_lag_gap,
                "signal_chop_score": pos.signal_chop_score,
                "signal_asset_move_pct": round(pos.signal_asset_move_pct * 100, 5),
                "signal_minutes_remaining": pos.signal_minutes_remaining,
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

    # ── Layer 2: Reversal exit — armed threshold crossback ────────────────

    async def _check_reversal_exit(
        self,
        pos: BracketPosition,
        yes_ask: float,
        no_ask: float,
        *,
        yes_bid: float = 0.0,
        no_bid: float = 0.0,
    ) -> None:
        """
        Sell P1 immediately when momentum crosses back below the armed threshold.

        Once Phase 2 has been armed (safe_y reached) — or tightened to ideal_y —
        the P1 reversal threshold is:

            p1_reversal_threshold = 1 - safe_opposite_price

        Example for a NO bet filled at 0.59:
          • safe_y arms when NO rises to ~0.63  → safe_opposite_price = 0.37
            → p1_reversal_threshold = 0.63
          • If ideal_y tightens to NO 0.68      → safe_opposite_price = 0.32
            → p1_reversal_threshold = 0.68  (ratchets up with momentum)

        Trigger: momentum_ask ≤ p1_reversal_threshold - reversal_exit_buffer

        A small buffer (default 0.01) is required before firing to protect
        against noise on positions with thin gaps above the threshold.

        Fires in PHASE1_FILLED (after arming, before breach) and
        PHASE2_PENDING (resting P2 order live).  In the latter case the
        resting GTC order is cancelled before P1 is sold.

        Hard exit remains as backstop if FAK finds no liquidity.
        """
        if pos.hard_exit_reason or pos.early_exit_partial_reason:
            return
        if pos.safe_opposite_price <= 0:
            return  # not armed yet
        # Block sells until Polygon token settlement is confirmed.
        if not pos.p1_sell_ready:
            return
        # When phase2_harvest_enabled=False, _update_phase2_markers runs unconditionally
        # and sets safe_opposite_price for ALL survivors.  Reversal exit must be
        # explicitly gated off so it doesn't fire for runner-profile positions.
        if not bool(getattr(self._cfg, "phase2_harvest_enabled", True)):
            return

        momentum_ask = yes_ask if pos.momentum_side == "YES" else no_ask
        momentum_bid = yes_bid if pos.momentum_side == "YES" else no_bid
        if momentum_ask <= 0:
            return

        # p1_reversal_threshold: P1 token price at time of arming/tightening.
        # safe_opposite_price is auto-tightened when ideal_y is reached, so
        # this always reflects the highest confirmed momentum level.
        p1_reversal_threshold = round(1.0 - pos.safe_opposite_price, 6)

        # Small buffer below threshold — avoids noise on thin-gap positions.
        reversal_exit_buffer = float(
            getattr(self._cfg, "reversal_exit_buffer", 0.01) or 0.01
        )
        trigger_price = round(p1_reversal_threshold - reversal_exit_buffer, 6)

        if momentum_ask > trigger_price:
            return  # reversal not confirmed yet

        # Respect minimum hold time (same guard as crossback/shallow reversal).
        seconds_since_fill = time.time() - (pos.p1_filled_at or pos.opened_at)
        crossback_hold = float(getattr(self._cfg, "crossback_min_hold_seconds", 1.0) or 1.0)
        if seconds_since_fill < max(0.5, crossback_hold):
            return

        entry = pos.p1_fill_price or pos.p1_price
        logger.info(
            "BracketExecutor: ▶ Reversal exit triggered  asset={}  entry={:.4f}  "
            "arm_threshold={:.4f}  trigger={:.4f}  now={:.4f}  tightened={}  position_id={}",
            pos.asset, entry, p1_reversal_threshold, trigger_price,
            momentum_ask, pos.phase2_tightened, pos.position_id,
        )

        # Cancel any live Phase 2 resting GTC order before selling P1.
        if pos.p2_resting_order_id:
            logger.info(
                "BracketExecutor: reversal exit cancelling resting P2  "
                "asset={}  order_id={}  position_id={}",
                pos.asset, pos.p2_resting_order_id, pos.position_id,
            )
            await self._cancel_resting_p2_and_reconcile(pos, "reversal_exit")
            if pos.phase == BracketPhase.BRACKET_COMPLETE:
                # Race: P2 filled just before cancel — bracket locked, skip P1 sell.
                return

        # Refresh token sell allowance before FAK.
        ensure_allowance = getattr(self._client, "ensure_token_sell_allowance", None)
        if callable(ensure_allowance):
            try:
                await ensure_allowance(pos.p1_token_id)
            except Exception as exc:
                logger.warning(
                    "BracketExecutor: reversal exit allowance refresh failed — "
                    "proceeding anyway  asset={}  token={}  error={}  position_id={}",
                    pos.asset, pos.p1_token_id, exc, pos.position_id,
                )

        # FAK sweep — floor is just below entry so we never sell for less than
        # we paid (aside from taker fees).
        entry_floor = round(max(0.01, entry - 0.02), 2)
        dust_shares = float(getattr(self._cfg, "hard_exit_dust_shares", 0.5))

        filled_shares, fill_price_avg, remaining_shares = await self._sweep_book_sell(
            token_id=pos.p1_token_id,
            shares=pos.p1_shares,
            position_id=pos.position_id,
            asset=pos.asset,
            client_order_id_prefix=f"{pos.position_id}-rev",
            dust_shares=dust_shares,
            fallback_floor=entry_floor,
            refresh_allowance=False,
        )

        if filled_shares > 0:
            fill_price = fill_price_avg
            entry_cost    = entry      * (1.0 + taker_fee(entry,      category="crypto price"))
            exit_proceeds = fill_price * (1.0 - taker_fee(fill_price, category="crypto price"))
            pnl = round((exit_proceeds - entry_cost) * filled_shares, 4)

            pos.hard_exit_filled_shares = filled_shares
            pos.hard_exit_fill_price    = fill_price
            pos.actual_pnl_usd          = pnl

            if remaining_shares <= dust_shares + 1e-6:
                pos.phase            = BracketPhase.HARD_EXITED
                pos.hard_exit_reason = "REVERSAL_EXIT"
                pos.p1_shares        = 0.0
                pos.closed_at        = time.time()
            else:
                pos.p1_shares = remaining_shares
                pos.early_exit_partial_reason = "REVERSAL_EXIT_PARTIAL"
                logger.info(
                    "BracketExecutor: reversal exit partial fill — hard exit handles "
                    "remaining  asset={}  filled={:.3f}  remaining={:.3f}  position_id={}",
                    pos.asset, filled_shares, remaining_shares, pos.position_id,
                )

            self._audit({
                "type": "REVERSAL_EXIT",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "entry_price": entry,
                "p1_reversal_threshold": p1_reversal_threshold,
                "trigger_price": trigger_price,
                "momentum_price_at_exit": round(momentum_ask, 4),
                "fill_price": round(fill_price, 6),
                "shares": filled_shares,
                "actual_pnl_usd": pnl,
                "was_tightened": pos.phase2_tightened,
                "execution_mode": self.execution_mode,
            })
            logger.info(
                "BracketExecutor: ✅ Reversal exit filled  asset={}  "
                "fill={:.4f}  entry={:.4f}  pnl=${:.4f}  shares={:.2f}  position_id={}",
                pos.asset, fill_price, entry, pnl, filled_shares, pos.position_id,
            )
        else:
            logger.warning(
                "BracketExecutor: reversal exit NO FILL — hard exit remains as backstop  "
                "asset={}  position_id={}",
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
        if pos.phase != BracketPhase.PHASE1_FILLED:
            return
        if pos.hard_exit_reason or pos.early_exit_partial_reason:
            return
        # Only fires when Phase 2 was NEVER armed
        if pos.safe_opposite_price > 0:
            return
        # Block sells until Polygon token settlement is confirmed (typically ~90-120s).
        # Attempting sells before the token is credited always fails with
        # "not enough balance / allowance" and just wastes API calls.
        if not pos.p1_sell_ready:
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
            fallback_floor=round(max(0.01, start_price - 0.03), 2),  # tightened from -0.15 — sweep max 3c below trigger; hard exit handles remaining shares
            refresh_allowance=False,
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
                "remaining_shares": remaining_shares,
                "actual_pnl_usd": pnl,
                "seconds_held": round(time.time() - (pos.p1_filled_at or pos.opened_at), 1),
                "seconds_to_window_close": round(pos.window_close_ts - time.time(), 1),
                "signal_lag_gap": pos.signal_lag_gap,
                "signal_chop_score": pos.signal_chop_score,
                "signal_asset_move_pct": round(pos.signal_asset_move_pct * 100, 5),
                "signal_minutes_remaining": pos.signal_minutes_remaining,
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

    async def _update_phase2_markers(
        self,
        pos: BracketPosition,
        yes_ask: float,
        no_ask: float,
        *,
        yes_bid: float = 0.0,
        no_bid: float = 0.0,
    ) -> None:
        """
        Update Phase 2 state markers unconditionally every poll cycle.

        This is the state-tracking portion extracted from _check_phase2.
        It ONLY updates position state fields — NO order placement occurs here.
        Runs before rescue bracket so rescue reads fresh safe_opposite_price.

        Updates: min_opposite_price, safe_opposite_price, phase2_tightened,
                 phase1_reached_momentum_price, phase2_reached_momentum_price,
                 dipped_below_safe_price, p2_breach_ts, and virtual-arm state.
        """
        # Runner profile: Phase 2 markers disabled — runner uses its own state machine.
        if not bool(getattr(self._cfg, "runner_phase2_markers_enabled", True)):
            return

        y_price = no_ask if pos.momentum_side == "YES" else yes_ask
        momentum_now = yes_ask if pos.momentum_side == "YES" else no_ask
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
        virtual_arm_enabled = bool(
            getattr(self._cfg, "phase2_virtual_arm_from_peak_enabled", False)
        )
        virtual_arm_buffer = max(
            float(getattr(self._cfg, "phase2_virtual_arm_buffer_cents", 0.0) or 0.0),
            0.0,
        )
        virtual_safe_trigger_momentum = 0.0
        if profitable_y_ceiling > 0:
            virtual_safe_trigger_momentum = max(
                0.0,
                1.0 - profitable_y_ceiling + virtual_arm_buffer,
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
                pos.phase1_reached_momentum_price = round(
                    max(float(pos.phase1_reached_momentum_price or 0.0), float(momentum_now or 0.0)),
                    6,
                )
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
            elif (
                virtual_arm_enabled
                and profitable_y_ceiling > 0
                and pos.peak_momentum_price > 0
                and pos.peak_momentum_price >= virtual_safe_trigger_momentum
            ):
                pos.safe_opposite_price = round(profitable_y_ceiling, 6)
                pos.phase1_reached_momentum_price = round(
                    max(float(pos.phase1_reached_momentum_price or 0.0), float(pos.peak_momentum_price or 0.0)),
                    6,
                )
                logger.info(
                    "BracketExecutor: Phase 2 virtually armed from momentum peak  asset={}  "
                    "safe_y={:.4f}  peak_momentum={:.4f}  virtual_trigger={:.4f}  "
                    "profit_ceiling={:.4f}  x_cost={:.4f}  position_id={}",
                    pos.asset,
                    pos.safe_opposite_price,
                    pos.peak_momentum_price,
                    virtual_safe_trigger_momentum,
                    profitable_y_ceiling,
                    x_cost,
                    pos.position_id,
                )
                self._audit({
                    "type": "PHASE2_SAFE_ARMED_VIRTUAL",
                    "position_id": pos.position_id,
                    "asset": pos.asset,
                    "safe_opposite_price": pos.safe_opposite_price,
                    "profit_ceiling": round(profitable_y_ceiling, 6),
                    "peak_momentum_price": round(pos.peak_momentum_price, 6),
                    "virtual_trigger_momentum": round(virtual_safe_trigger_momentum, 6),
                })
            return

        safe_price = pos.safe_opposite_price

        # Compute the y2 "ideal anchor"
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
            ideal_y = float(self._cfg.target_y_price)
        virtual_ideal_trigger_momentum = 0.0
        if ideal_y > 0:
            virtual_ideal_trigger_momentum = max(
                0.0,
                1.0 - ideal_y + virtual_arm_buffer,
            )

        # Tighten the Phase 2 anchor from y1 (safe_y) down to y2 (ideal_y).
        if (
            not pos.phase2_tightened
            and ideal_y > 0
            and ideal_y < safe_price
            and y_price <= ideal_y
        ):
            y1_price = safe_price
            pos.safe_opposite_price = round(y_price, 6)
            safe_price = pos.safe_opposite_price
            pos.phase2_tightened = True
            pos.phase2_reached_momentum_price = round(
                max(float(pos.phase2_reached_momentum_price or 0.0), float(momentum_now or 0.0)),
                6,
            )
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
        elif (
            not pos.phase2_tightened
            and ideal_y > 0
            and ideal_y < safe_price
            and virtual_arm_enabled
            and pos.peak_momentum_price > 0
            and pos.peak_momentum_price >= virtual_ideal_trigger_momentum
        ):
            y1_price = safe_price
            pos.safe_opposite_price = round(ideal_y, 6)
            safe_price = pos.safe_opposite_price
            pos.phase2_tightened = True
            pos.phase2_reached_momentum_price = round(
                max(float(pos.phase2_reached_momentum_price or 0.0), float(pos.peak_momentum_price or 0.0)),
                6,
            )
            pos.dipped_below_safe_price = True
            logger.info(
                "BracketExecutor: Phase 2 virtually tightened to ideal y2 from momentum peak  asset={}  "
                "y1={:.4f}  y2={:.4f}  peak_momentum={:.4f}  virtual_trigger={:.4f}  "
                "ideal_y_target={:.4f}  position_id={}",
                pos.asset,
                y1_price,
                safe_price,
                pos.peak_momentum_price,
                virtual_ideal_trigger_momentum,
                ideal_y,
                pos.position_id,
            )
            self._audit({
                "type": "PHASE2_SAFE_TIGHTENED_VIRTUAL",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "y1_safe_price": round(y1_price, 6),
                "y2_ideal_price": round(safe_price, 6),
                "safe_opposite_price": safe_price,
                "ideal_y_target": round(ideal_y, 6),
                "peak_momentum_price": round(pos.peak_momentum_price, 6),
                "virtual_trigger_momentum": round(virtual_ideal_trigger_momentum, 6),
            })

        self._maybe_rearm_phase2_after_later_runner(pos)

        # Track breach state for marker purposes (no order placement here).
        reversal = self._cfg.phase2_reversal_threshold
        breached_safe = pos.min_opposite_price <= safe_price - reversal
        if breached_safe and not pos.dipped_below_safe_price:
            pos.p2_breach_ts = time.time()
            self._audit({
                "type": "PHASE2_SAFE_BREACHED",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "safe_opposite_price": safe_price,
                "y_price": round(pos.min_opposite_price, 6),
            })
        if not (pos.phase2_tightened and pos.dipped_below_safe_price):
            pos.dipped_below_safe_price = bool(breached_safe)

    async def _execute_phase2_harvest(
        self,
        pos: BracketPosition,
        yes_ask: float,
        no_ask: float,
        *,
        yes_bid: float = 0.0,
        no_bid: float = 0.0,
    ) -> None:
        """
        Execute Phase 2 harvest orders (order-placement portion only).

        Gated by phase2_harvest_enabled (default True) so old profile behaviour
        is completely unchanged.  New runner profile sets phase2_harvest_enabled=false
        to disable harvesting while still tracking markers via _update_phase2_markers.

        This delegates immediately to _check_phase2 which contains the full
        order-placement logic.  Callers should already have called
        _update_phase2_markers before this method.
        """
        if not bool(getattr(self._cfg, "phase2_harvest_enabled", True)):
            return
        await self._check_phase2(pos, yes_ask, no_ask, yes_bid=yes_bid, no_bid=no_bid)

    async def _check_phase2(
        self,
        pos: BracketPosition,
        yes_ask: float,
        no_ask: float,
        *,
        yes_bid: float = 0.0,
        no_bid: float = 0.0,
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
        momentum_now = yes_ask if pos.momentum_side == "YES" else no_ask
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
        virtual_arm_enabled = bool(
            getattr(self._cfg, "phase2_virtual_arm_from_peak_enabled", False)
        )
        virtual_arm_buffer = max(
            float(getattr(self._cfg, "phase2_virtual_arm_buffer_cents", 0.0) or 0.0),
            0.0,
        )
        virtual_safe_trigger_momentum = 0.0
        if profitable_y_ceiling > 0:
            virtual_safe_trigger_momentum = max(
                0.0,
                1.0 - profitable_y_ceiling + virtual_arm_buffer,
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
                pos.phase1_reached_momentum_price = round(
                    max(float(pos.phase1_reached_momentum_price or 0.0), float(momentum_now or 0.0)),
                    6,
                )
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
            elif (
                virtual_arm_enabled
                and profitable_y_ceiling > 0
                and pos.peak_momentum_price > 0
                and pos.peak_momentum_price >= virtual_safe_trigger_momentum
            ):
                pos.safe_opposite_price = round(profitable_y_ceiling, 6)
                pos.phase1_reached_momentum_price = round(
                    max(float(pos.phase1_reached_momentum_price or 0.0), float(pos.peak_momentum_price or 0.0)),
                    6,
                )
                logger.info(
                    "BracketExecutor: Phase 2 virtually armed from momentum peak  asset={}  "
                    "safe_y={:.4f}  peak_momentum={:.4f}  virtual_trigger={:.4f}  "
                    "profit_ceiling={:.4f}  x_cost={:.4f}  position_id={}",
                    pos.asset,
                    pos.safe_opposite_price,
                    pos.peak_momentum_price,
                    virtual_safe_trigger_momentum,
                    profitable_y_ceiling,
                    x_cost,
                    pos.position_id,
                )
                self._audit({
                    "type": "PHASE2_SAFE_ARMED_VIRTUAL",
                    "position_id": pos.position_id,
                    "asset": pos.asset,
                    "safe_opposite_price": pos.safe_opposite_price,
                    "profit_ceiling": round(profitable_y_ceiling, 6),
                    "peak_momentum_price": round(pos.peak_momentum_price, 6),
                    "virtual_trigger_momentum": round(virtual_safe_trigger_momentum, 6),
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
        virtual_ideal_trigger_momentum = 0.0
        if ideal_y > 0:
            virtual_ideal_trigger_momentum = max(
                0.0,
                1.0 - ideal_y + virtual_arm_buffer,
            )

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
            pos.phase2_reached_momentum_price = round(
                max(float(pos.phase2_reached_momentum_price or 0.0), float(momentum_now or 0.0)),
                6,
            )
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
        elif (
            not pos.phase2_tightened
            and ideal_y > 0
            and ideal_y < safe_price
            and virtual_arm_enabled
            and pos.peak_momentum_price > 0
            and pos.peak_momentum_price >= virtual_ideal_trigger_momentum
        ):
            y1_price = safe_price
            pos.safe_opposite_price = round(ideal_y, 6)
            safe_price = pos.safe_opposite_price
            pos.phase2_tightened = True
            pos.phase2_reached_momentum_price = round(
                max(float(pos.phase2_reached_momentum_price or 0.0), float(pos.peak_momentum_price or 0.0)),
                6,
            )
            pos.dipped_below_safe_price = True
            logger.info(
                "BracketExecutor: Phase 2 virtually tightened to ideal y2 from momentum peak  asset={}  "
                "y1={:.4f}  y2={:.4f}  peak_momentum={:.4f}  virtual_trigger={:.4f}  "
                "ideal_y_target={:.4f}  position_id={}",
                pos.asset,
                y1_price,
                safe_price,
                pos.peak_momentum_price,
                virtual_ideal_trigger_momentum,
                ideal_y,
                pos.position_id,
            )
            self._audit({
                "type": "PHASE2_SAFE_TIGHTENED_VIRTUAL",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "y1_safe_price": round(y1_price, 6),
                "y2_ideal_price": round(safe_price, 6),
                "safe_opposite_price": safe_price,
                "ideal_y_target": round(ideal_y, 6),
                "peak_momentum_price": round(pos.peak_momentum_price, 6),
                "virtual_trigger_momentum": round(virtual_ideal_trigger_momentum, 6),
            })

        self._maybe_rearm_phase2_after_later_runner(pos)

        # ── OG peak-reversal mode (user design) ──────────────────────────────
        # When enabled: do NOT buy on breach.  Instead track YES peak and only
        # buy opposite when YES falls phase2_peak_reversal_cents from its peak.
        # This lets profitable runs extend to 0.80-0.99 instead of locking at 0.63.
        # Pattern: arm at safe_y → tighten at ideal_y → buy on first reversal from peak.
        if bool(getattr(self._cfg, "phase2_peak_reversal_mode", False)):
            momentum_ask_now = momentum_now
            peak_reversal_cents = self._phase2_peak_reversal_threshold(pos)
            fell_from_peak = pos.peak_momentum_price - momentum_ask_now

            # ── BTC-lead Phase 2 early reversal ──────────────────────────
            # When btc_phase2_reversal_enabled=true AND peak_reversal_mode is on:
            # Fire Phase 2 as soon as BTC shows N consecutive adverse ticks,
            # BEFORE Polymarket reprices.  This catches V-shape single-poll
            # reversals (e.g. NO goes 0.71→0.46 in one 200ms tick) where the
            # normal fell_from_peak check fires at the already-crashed price.
            #
            # Requirements before firing:
            #   1. Phase 2 armed (safe_opposite_price > 0 and peak > 0)
            #   2. net_margin is already profitable (we're in the profit zone)
            #   3. Opposite side is within the profitable ceiling
            #   4. N consecutive adverse BTC ticks confirmed
            #   5. Not already attempted/fired
            if (
                not pos.btc_phase2_reversal_fired
                and bool(getattr(self._cfg, "btc_phase2_reversal_enabled", False))
                and pos.safe_opposite_price > 0          # Phase 2 is armed
                and pos.peak_momentum_price > 0          # we've seen a momentum peak
                and fell_from_peak >= peak_reversal_cents
                and net_margin >= min_locked_profit       # profitable entry
                and not pos.p2_resting_order_id
                and self._phase2_attempt_open(pos)
            ):
                btc_p2_n   = int(getattr(self._cfg, "btc_phase2_consecutive_ticks", 3) or 3)
                btc_p2_pct = float(getattr(self._cfg, "btc_phase2_tick_min_move_pct", 0.0001) or 0.0001)
                btc_adv    = self._btc_consecutive_adverse_ticks(pos, n_required=btc_p2_n, min_move_pct=btc_p2_pct)

                if btc_adv >= btc_p2_n:
                    pos.btc_phase2_reversal_fired = True
                    logger.info(
                        "BracketExecutor: ⚡ BTC PHASE2 EARLY REVERSAL — {} adverse BTC ticks  "
                        "asset={}  peak={:.4f}  now={:.4f}  fell={:.4f}c  safe_y={:.4f}  "
                        "tightened={}  opp_ask={:.4f}  net_margin={:.4f}  position_id={}",
                        btc_adv, pos.asset, pos.peak_momentum_price, momentum_ask_now,
                        fell_from_peak, pos.safe_opposite_price,
                        pos.phase2_tightened, y_price, net_margin, pos.position_id,
                    )
                self._audit({
                    "type": "PHASE2_BTC_EARLY_REVERSAL",
                        "position_id": pos.position_id,
                        "asset": pos.asset,
                        "peak_momentum_price": round(pos.peak_momentum_price, 4),
                        "momentum_now": round(momentum_ask_now, 4),
                        "fell_from_peak": round(fell_from_peak, 4),
                        "adverse_btc_ticks": btc_adv,
                        "safe_y": round(pos.safe_opposite_price, 4),
                        "was_tightened": pos.phase2_tightened,
                        "opp_ask": round(y_price, 4),
                        "net_margin": round(net_margin, 4),
                        "ts": time.time(),
                    "ts_iso": datetime.utcnow().isoformat() + "+00:00",
                })
                _momentum_bid_btc = yes_bid if pos.momentum_side == "YES" else no_bid
                self._record_reversal_snapshot(
                    pos,
                    momentum_price=momentum_ask_now,
                    action="SELL_ORIGINAL" if pos.p1_sell_ready and _momentum_bid_btc > 0 else "FAK_BUY_OPPOSITE",
                    attempt_price=_momentum_bid_btc if pos.p1_sell_ready and _momentum_bid_btc > 0 else y_price,
                )
                _sold_btc = await self._attempt_sell_exit(
                    pos, _momentum_bid_btc, y_price, trigger_type="BTC_EARLY"
                )
                if not _sold_btc:
                    await self._place_phase2_reversal_ladder(
                        pos,
                        y_price,
                        profitable_y_ceiling,
                        attempt_context="PHASE2_BTC_EARLY",
                    )
                    return  # don't fall through to normal peak-reversal check

            # ── Normal Polymarket-based peak-reversal check ───────────────
            #
            # NOTE (potential improvement — left inactive, bot works fine without it):
            # Phase 2 currently fires the FOK as soon as the peak-reversal condition
            # is met, even when the actual opposite ask is far from the target price
            # (e.g. YES ask = 0.72, Phase 2 target = 0.39 → 33¢ gap → always fails).
            # A future improvement would be to gate the FOK attempt on ask proximity:
            #
            #   p2_ask_gate_enabled = getattr(self._cfg, "phase2_ask_gate_enabled", False)
            #   ask_is_near_target   = (momentum_ask_now <= y_price + 0.02)
            #   if p2_ask_gate_enabled and not ask_is_near_target:
            #       pass  # skip — ask too far from target, FOK will fail
            #
            # To activate: add `phase2_ask_gate_enabled: true` to config.yaml under
            # the polymarket_btc_5m profile.  Leave false (default) to keep current
            # behaviour which was working fine and may still catch fast-drop entries.
            if (
                pos.peak_momentum_price > 0
                and fell_from_peak >= peak_reversal_cents
                and (net_margin >= min_locked_profit or pos.safe_opposite_price > 0)
                # ↑ FIX: allow Phase 2 if safe_y was ever armed (pos.safe_opposite_price > 0),
                # even when current net_margin is negative due to a fast price gap.
                # Root cause of missed +$3 win: YES ran 0.58→0.74 (+16c), market gapped
                # back to 0.52 in one 0.5s poll — Phase 2 never saw YES at 0.71 (the
                # profitable reversal). At YES=0.52 net_margin was negative → blocked.
                # If safe_y was armed, the trade WAS profitable at some earlier point;
                # allow Phase 2 to fire and exit gracefully instead of rescue taking over.
                and not pos.p2_resting_order_id      # only fire once
                and self._phase2_attempt_open(pos)   # not already spent, or explicitly re-armed
                and (                                # ask-proximity gate (disable via config)
                    not bool(getattr(self._cfg, "phase2_ask_gate_enabled", False))
                    or momentum_ask_now <= y_price + 0.02
                )
            ):
                if self._hold_proven_runner_against_expensive_opposite(
                    pos,
                    entry=x_cost,
                    momentum_ask=momentum_ask_now,
                    opposite_ask=y_price,
                    context="phase2_peak_reversal",
                ):
                    return
                logger.info(
                    "BracketExecutor: 🔄 Phase 2 peak reversal!  asset={}  "
                    "peak={:.4f}  now={:.4f}  fell={:.4f}c  safe_y={:.4f}  "
                    "tightened={}  net_margin={:.4f}  position_id={}",
                    pos.asset, pos.peak_momentum_price, momentum_ask_now,
                    fell_from_peak, pos.safe_opposite_price,
                    pos.phase2_tightened, net_margin, pos.position_id,
                )
                self._audit({
                    "type": "PHASE2_PEAK_REVERSAL",
                    "position_id": pos.position_id,
                    "asset": pos.asset,
                    "peak_momentum_price": round(pos.peak_momentum_price, 4),
                    "momentum_now": round(momentum_ask_now, 4),
                    "fell_from_peak": round(fell_from_peak, 4),
                    "safe_y": round(pos.safe_opposite_price, 4),
                    "was_tightened": pos.phase2_tightened,
                    "net_margin": round(net_margin, 4),
                })
                _momentum_bid_pm = yes_bid if pos.momentum_side == "YES" else no_bid
                self._record_reversal_snapshot(
                    pos,
                    momentum_price=momentum_ask_now,
                    action="SELL_ORIGINAL" if pos.p1_sell_ready and _momentum_bid_pm > 0 else "FAK_BUY_OPPOSITE",
                    attempt_price=_momentum_bid_pm if pos.p1_sell_ready and _momentum_bid_pm > 0 else y_price,
                )
                _sold_pm = await self._attempt_sell_exit(
                    pos, _momentum_bid_pm, y_price, trigger_type="PEAK_REVERSAL"
                )
                if not _sold_pm:
                    await self._place_phase2_reversal_ladder(
                        pos,
                        y_price,
                        profitable_y_ceiling,
                        attempt_context="PHASE2_PEAK_REVERSAL",
                    )
            return  # skip resting-limit / FOK-reclaim paths entirely

        # Require continuation below the remembered safe level before we count
        # a reclaim as meaningful.
        breached_safe = pos.min_opposite_price <= safe_price - reversal
        is_resting_mode = bool(getattr(self._cfg, "phase2_resting_limit_enabled", False))

        # Resting limit path: post GTC on first breach — cannot use
        # `not pos.dipped_below_safe_price` because the TIGHTEN step
        # pre-sets that flag.  Use `not pos.p2_resting_order_id` to
        # guard against duplicate postings.
        if breached_safe and is_resting_mode and not pos.p2_resting_order_id:
            logger.info(
                "BracketExecutor: Phase 2 continuation confirmed  asset={}  "
                "safe_y={:.4f}  floor_now={:.4f}  position_id={}",
                pos.asset, safe_price, pos.min_opposite_price, pos.position_id,
            )
            pos.p2_breach_ts = time.time()
            self._audit({
                "type": "PHASE2_SAFE_BREACHED",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "safe_opposite_price": safe_price,
                "y_price": round(pos.min_opposite_price, 6),
            })
            pos.dipped_below_safe_price = True
            await self._post_phase2_resting_order(pos, safe_price)
            return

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

        # In resting-limit mode the GTC order owns Phase 2 placement.
        # The BREACH path above posts the resting order and returns; the FOK
        # reclaim trigger must be suppressed so we don't accidentally place an
        # immediate FOK buy on the same tick that tighten sets dipped=True.
        if bool(getattr(self._cfg, "phase2_resting_limit_enabled", False)):
            return

        # Cooldown gate (after tracking safe-level state)
        if not pos.p2_later_runner_rearmed and time.time() - pos.p2_last_attempt_ts < self._P2_RETRY_COOLDOWN:
            return

        # Reclaim must come back to the remembered safe level without chasing
        # materially above it.
        if y_price < safe_price or y_price > safe_price + reversal:
            return
        if net_margin < min_locked_profit:
            return

        momentum_ask_now = yes_ask if pos.momentum_side == "YES" else no_ask
        if self._hold_proven_runner_against_expensive_opposite(
            pos,
            entry=x_cost,
            momentum_ask=momentum_ask_now,
            opposite_ask=y_price,
            context="phase2_reclaim",
        ):
            return

        logger.info(
            "BracketExecutor: ▶ Phase 2 reclaim trigger!  "
            "asset={}  safe_y={:.4f}  y_floor={:.4f}  y_now={:.4f}  "
            "x_cost={:.4f}  net_margin={:.4f}  position_id={}",
            pos.asset, safe_price, pos.min_opposite_price, y_price,
            x_cost, net_margin, pos.position_id,
        )
        _momentum_bid_reclaim = yes_bid if pos.momentum_side == "YES" else no_bid
        self._record_reversal_snapshot(
            pos,
            momentum_price=momentum_ask_now,
            action="SELL_ORIGINAL" if pos.p1_sell_ready and _momentum_bid_reclaim > 0 else "FAK_BUY_OPPOSITE",
            attempt_price=_momentum_bid_reclaim if pos.p1_sell_ready and _momentum_bid_reclaim > 0 else y_price,
        )
        _sold_reclaim = await self._attempt_sell_exit(
            pos, _momentum_bid_reclaim, y_price, trigger_type="RECLAIM"
        )
        if not _sold_reclaim:
            await self._place_phase2_reversal_ladder(
                pos,
                y_price,
                profitable_y_ceiling,
                attempt_context="PHASE2_RECLAIM",
            )

    async def _attempt_sell_exit(
        self,
        pos: BracketPosition,
        momentum_bid: float,
        opposite_ask: float,
        trigger_type: str,
    ) -> bool:
        """
        Try to sell the momentum-side tokens as the primary Phase 2 exit.

        Sell-YES is attempted first because:
          • It is immediate (cash realised now, no settlement wait)
          • Avoids counterparty/settlement risk
          • On fast V-reversals, YES bid is still near the peak price —
            selling before NO reprices often captures more profit

        Math note: sell vs buy comparison:
          sell_profit = YES_bid - entry            (immediate)
          buy_profit  = 1 - entry - NO_ask         (at settlement)
          Sell wins when YES_bid + NO_ask > 1.0    (true with any spread > 0)

        Falls back to buy-NO (_place_phase2) if:
          • tokens not yet settled (p1_sell_ready = False, <120s after fill)
          • momentum_bid is zero / no book depth → FAK returns unfilled
          • partial fill → remaining shares passed to _place_phase2

        Returns True  if the full position was exited via sell (caller should return).
        Returns False if sell was skipped / partially filled — caller should call
                      _place_phase2 for any remaining shares.
        """
        now_ts = time.time()
        entry  = pos.p1_fill_price or pos.p1_price

        # Only available when tokens have settled on-chain (~120s after fill).
        # The API rejects sell orders during the settlement window.
        if not pos.p1_sell_ready:
            logger.debug(
                "BracketExecutor: sell exit skipped — tokens not yet settled  "
                "asset={}  trigger={}  position_id={}",
                pos.asset, trigger_type, pos.position_id,
            )
            return False

        if momentum_bid <= 0 or not pos.p1_token_id:
            return False

        _sell_profit = round(momentum_bid - entry, 4)
        _buy_profit  = round(1.0 - entry - opposite_ask, 4)
        shares_needed = pos.p1_shares - float(pos.p2_partial_filled_shares or 0.0)

        self._audit({
            "type": "PHASE2_SELL_CHECK",
            "position_id": pos.position_id,
            "asset": pos.asset,
            "trigger": trigger_type,
            "entry": round(entry, 4),
            "momentum_bid": round(momentum_bid, 4),
            "opposite_ask": round(opposite_ask, 4),
            "sell_profit_per_share": _sell_profit,
            "buy_profit_per_share": _buy_profit,
            "p1_sell_ready": pos.p1_sell_ready,
            "ts": now_ts,
            "ts_iso": datetime.utcnow().isoformat() + "+00:00",
        })
        logger.info(
            "BracketExecutor: 🔀 Phase 2 smart exit  asset={}  trigger={}  "
            "sell_profit={:.4f}  buy_profit={:.4f}  bid={:.4f}  opp_ask={:.4f}  position_id={}",
            pos.asset, trigger_type, _sell_profit, _buy_profit,
            momentum_bid, opposite_ask, pos.position_id,
        )

        # Attempt FAK sell at current momentum bid.
        # FOLLOW_TAKER fills at the best available bid immediately.
        # Zero fill = no book depth at this price → fall back to buy-NO.
        _sell_price = round(momentum_bid, 2)
        try:
            _sell_result = await self._client.place_sell_order(
                token_id=pos.p1_token_id,
                price=_sell_price,
                size=shares_needed,
                entry_style="FOLLOW_TAKER",
            )
        except Exception as _exc:
            logger.warning(
                "BracketExecutor: Phase 2 sell order failed — falling back to buy-NO  "
                "asset={}  sell_price={:.4f}  error={}  position_id={}",
                pos.asset, _sell_price, _exc, pos.position_id,
            )
            return False

        _sell_status    = str(_sell_result.get("status") or "").upper() if _sell_result else ""
        _sell_fill_px   = float(
            (_sell_result or {}).get("average_fill_price")
            or (_sell_result or {}).get("price")
            or _sell_price
        )
        _sell_fill_size = float(
            (_sell_result or {}).get("filled_size")
            or (_sell_result or {}).get("size")
            or 0.0
        )
        _sell_filled = (
            _sell_result is not None
            and _sell_fill_size > 0
            and ("MATCHED" in _sell_status or "FILLED" in _sell_status)
        )

        if not _sell_filled:
            logger.info(
                "BracketExecutor: Phase 2 sell zero fill — falling back to buy-NO  "
                "asset={}  status={}  sell_price={:.4f}  position_id={}",
                pos.asset, _sell_status, _sell_price, pos.position_id,
            )
            return False

        # Compute realized PnL
        _entry_cost    = entry * (1.0 + taker_fee(entry, category="crypto price"))
        _exit_proceeds = _sell_fill_px * (1.0 - taker_fee(_sell_fill_px, category="crypto price"))
        _sell_pnl      = round((_exit_proceeds - _entry_cost) * _sell_fill_size, 4)
        _remaining     = round(max(0.0, shares_needed - _sell_fill_size), 6)

        pos.actual_pnl_usd          += _sell_pnl
        pos.hard_exit_filled_shares  = round((pos.hard_exit_filled_shares or 0.0) + _sell_fill_size, 6)
        pos.hard_exit_fill_price     = _sell_fill_px
        pos.hard_exit_reason         = f"PHASE2_SELL_{trigger_type}"
        pos.reversal_action_fill_price = round(_sell_fill_px, 6)

        self._audit({
            "type": "PHASE2_SELL_FILLED",
            "position_id": pos.position_id,
            "asset": pos.asset,
            "trigger": trigger_type,
            "entry": round(entry, 4),
            "sell_fill_price": round(_sell_fill_px, 4),
            "sell_fill_size": round(_sell_fill_size, 4),
            "pnl": _sell_pnl,
            "remaining_shares": round(_remaining, 4),
            "sell_vs_buy_profit_diff": round(_sell_profit - _buy_profit, 4),
            "execution_mode": self.execution_mode,
            "ts": now_ts,
            "ts_iso": datetime.utcnow().isoformat() + "+00:00",
        })

        if _remaining <= 0.5:
            # Full exit via sell — done
            pos.p1_shares = 0.0
            pos.phase     = BracketPhase.HARD_EXITED
            logger.info(
                "BracketExecutor: ✅ Phase 2 SELL exit complete  asset={}  trigger={}  "
                "sold@{:.4f}  size={:.2f}  pnl=${:.4f}  position_id={}",
                pos.asset, trigger_type, _sell_fill_px, _sell_fill_size, _sell_pnl, pos.position_id,
            )
            return True
        else:
            # Partial sell — reduce shares and fall through to buy-NO for rest
            pos.p1_shares = _remaining
            logger.info(
                "BracketExecutor: ⚡ Phase 2 sell partial {:.2f}/{:.2f}  "
                "pnl=${:.4f} locked  buying NO for {:.2f} remaining  asset={}  position_id={}",
                _sell_fill_size, _sell_fill_size + _remaining,
                _sell_pnl, _remaining, pos.asset, pos.position_id,
            )
            return False  # caller continues to buy-NO for remaining

    async def _place_phase2(
        self,
        pos: BracketPosition,
        y_price: float,
        fok_ceiling: float,
        *,
        budget_min_floor_override: float | None = None,
        attempt_context: str = "PHASE2",
    ) -> str:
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
        pos.p2_last_attempt_peak_momentum_price = float(pos.peak_momentum_price or 0.0)
        pos.p2_last_attempt_was_tightened = bool(pos.phase2_tightened)
        pos.p2_later_runner_rearmed = False
        breach_to_submit_ms = round((p2_fok_submit_ts - pos.p2_breach_ts) * 1000, 1) if pos.p2_breach_ts > 0 else None

        entry_style = self._cfg.phase2_entry_style
        is_taker_style = entry_style in {"FOLLOW_TAKER", "FOLLOW_TAKER_PARTIAL"}
        # FAK partial-fill support: if a previous attempt partially filled,
        # only buy the REMAINING shares so we don't overshoot p1_shares.
        _already_partial = float(pos.p2_partial_filled_shares or 0.0)
        shares = pos.p1_shares - _already_partial   # remaining shares needed
        x_cost = pos.p1_fill_price or pos.p1_price

        # Polymarket enforces a $1 minimum notional per order.
        # Phase 2 buys the opposite side at a low price (e.g. 0.31) — with
        # 2 shares that's only $0.62, which is rejected.  Skip Phase 2 and
        # fall back to Phase 1 exit logic (reversal exit / hard exit) instead.
        _p2_min_notional = float(getattr(self._cfg, "min_order_notional_usd", 1.0) or 1.0)

        # FOLLOW_TAKER_PARTIAL gets the bounded live-price ladder.
        # Pure FOLLOW_TAKER keeps the old one-shot/one-retry behaviour.
        fok_entry_buffer = float(
            getattr(self._cfg, "phase2_fok_entry_buffer", 0.01) or 0.0
        )
        base_price = round(max(y_price + fok_entry_buffer, 0.01), 4)
        fok_slippage = float(getattr(self._cfg, "phase2_fok_retry_slippage", 0.02) or 0.0)
        if entry_style == "FOLLOW_TAKER_PARTIAL":
            taker_hard_ceiling = min(
                0.99,
                max(
                    fok_ceiling,
                    base_price + max(fok_slippage, 0.02) * (self._BUY_TAKER_IMMEDIATE_MAX_ATTEMPTS - 1),
                ),
            )
            attempt_prices = self._build_bounded_buy_taker_attempt_prices(
                first_price=base_price,
                hard_ceiling=taker_hard_ceiling,
                step=fok_slippage,
                shares=shares,
                min_notional=_p2_min_notional,
            )
        else:
            base_price = round(min(base_price, fok_ceiling, 0.99), 4)
            attempt_prices = [base_price]
            if is_taker_style and fok_slippage > 0:
                retry_price = round(min(y_price + fok_slippage, fok_ceiling, 0.99), 4)
                if retry_price >= base_price + 0.005:
                    attempt_prices.append(retry_price)
            attempt_prices = [
                p for p in attempt_prices
                if round(shares * p, 4) >= _p2_min_notional
            ]
        if not attempt_prices:
            logger.warning(
                "BracketExecutor: Phase 2 skipped — all prices below $1 notional floor  "
                "asset={}  shares={:.1f}  base_price={:.4f}  position_id={}",
                pos.asset, shares, base_price, pos.position_id,
            )
            self._audit({
                "type": "PHASE2_SKIPPED_NOTIONAL",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "reason": f"shares × price = {round(shares * base_price, 4):.4f} < min_notional {_p2_min_notional}",
                "shares": shares,
                "base_price": base_price,
                "min_notional": _p2_min_notional,
                "ts": time.time(),
                "ts_iso": datetime.utcnow().isoformat() + "+00:00",
            })
            pos.phase = BracketPhase.PHASE1_FILLED   # un-pend so exits still work
            return "NOTIONAL_BLOCKED"

        phase2_budget_min_floor = (
            float(budget_min_floor_override)
            if budget_min_floor_override is not None
            else float(getattr(self._cfg, "phase2_budget_min_floor_per_share", 0.0) or 0.0)
        )
        phase2_budget_floor_tolerance = float(
            getattr(self._cfg, "phase2_budget_floor_tolerance_per_share", 0.0) or 0.0
        )
        phase2_budget_blocked = False

        for attempt_idx, entry_price in enumerate(attempt_prices):
            is_retry = attempt_idx > 0
            pos.reversal_action = "FAK_BUY_OPPOSITE"
            pos.reversal_action_attempt_price = round(entry_price, 6)

            if self._bracket_budget_enabled():
                projected_floor = self._projected_bracket_floor_per_share(x_cost, entry_price)
                effective_min_floor = phase2_budget_min_floor - phase2_budget_floor_tolerance
                if projected_floor < effective_min_floor:
                    phase2_budget_blocked = True
                    logger.warning(
                        "BracketExecutor: phase2 blocked by bracket budget  asset={}  "
                        "p1={:.4f}  p2={:.4f}  projected_floor={:.4f}  min_floor={:.4f}  "
                        "tolerance={:.4f}  effective_min_floor={:.4f}  "
                        "position_id={}",
                        pos.asset,
                        x_cost,
                        entry_price,
                        projected_floor,
                        phase2_budget_min_floor,
                        phase2_budget_floor_tolerance,
                        effective_min_floor,
                        pos.position_id,
                    )
                    self._audit({
                        "type": "PHASE2_BUDGET_BLOCKED",
                        "position_id": pos.position_id,
                        "asset": pos.asset,
                        "p1_fill_price": x_cost,
                        "attempted_p2_price": entry_price,
                        "projected_floor_per_share": projected_floor,
                        "min_floor_per_share": phase2_budget_min_floor,
                        "floor_tolerance_per_share": phase2_budget_floor_tolerance,
                        "effective_min_floor_per_share": effective_min_floor,
                        "execution_mode": self.execution_mode,
                        "ts": time.time(),
                        "ts_iso": datetime.utcnow().isoformat() + "+00:00",
                    })
                    continue

            logger.info(
                "BracketExecutor: placing Phase 2{}  asset={}  style={}  "
                "token={}  price={:.4f}  shares={:.1f}",
                " (buy ladder retry)" if is_retry else "",
                pos.asset, entry_style, pos.p2_token_id, entry_price, shares,
            )

            try:
                result = await self._client.place_buy_order(
                    token_id=pos.p2_token_id,
                    price=entry_price,
                    size=shares,
                    entry_style=entry_style,
                    client_order_id=(
                        f"{pos.position_id}-p2"
                        if attempt_idx == 0
                        else f"{pos.position_id}-p2-a{attempt_idx}"
                    ),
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
                is_fak_no_match = (
                    entry_style == "FOLLOW_TAKER_PARTIAL"
                    and "no orders found to match" in exc_str
                )
                if attempt_idx + 1 < len(attempt_prices) and (is_fok_rejection or is_fak_no_match):
                    logger.info(
                        "BracketExecutor: Phase 2 taker rejection at {:.4f} — "
                        "retrying at {:.4f}",
                        entry_price, attempt_prices[attempt_idx + 1],
                    )
                    continue
                if is_fak_no_match:
                    pos.phase = BracketPhase.PHASE1_FILLED
                    if self._is_proven_runner(pos, x_cost):
                        logger.warning(
                            "BracketExecutor: Phase 2 FAK found no match  "
                            "asset={}  position_id={} — keeping rescue ceiling discipline "
                            "for proven runner",
                            pos.asset,
                            pos.position_id,
                        )
                    else:
                        pos.rescue_deep_cross = True
                        logger.warning(
                            "BracketExecutor: Phase 2 FAK found no match  "
                            "asset={}  position_id={} — rescue_deep_cross armed",
                            pos.asset,
                            pos.position_id,
                        )
                    self._audit({
                        "type": "PHASE2_NOT_FILLED",
                        "position_id": pos.position_id,
                        "asset": pos.asset,
                        "attempted_price": entry_price,
                        "attempt_prices": attempt_prices,
                        "error": str(exc),
                        "execution_mode": self.execution_mode,
                    })
                    return "NOT_FILLED"
                # Non-FOK error, or last attempt — revert for 15s cooldown retry.
                pos.phase = BracketPhase.PHASE1_FILLED
                if self._is_proven_runner(pos, x_cost):
                    logger.error(
                        "BracketExecutor: Phase 2 FAILED — {} (retry in {}s) — "
                        "keeping rescue ceiling discipline for proven runner",
                        exc,
                        self._P2_RETRY_COOLDOWN,
                    )
                else:
                    # Phase 2 failed — position is now fully naked/unhedged.
                    # Force rescue ceiling bypass so the next rescue tick buys the opposite
                    # immediately at market regardless of ask price.  Without this, the rescue
                    # ceiling blocks the hedge while the position bleeds to near-zero.
                    pos.rescue_deep_cross = True
                    logger.error(
                        "BracketExecutor: Phase 2 FAILED — {} (retry in {}s) — "
                        "rescue_deep_cross armed to bypass ceiling",
                        exc,
                        self._P2_RETRY_COOLDOWN,
                    )
                self._audit({
                    "type": "PHASE2_ORDER_FAILED",
                    "position_id": pos.position_id,
                    "asset": pos.asset,
                    "attempted_price": entry_price,
                    "breach_to_submit_ms": breach_to_submit_ms,
                    "error": str(exc),
                })
                return "ORDER_FAILED"

            pos.p2_order_id = result.get("exchange_order_id", "")
            pos.p2_price = entry_price
            pos.p2_shares = shares
            pos.p2_notional_usd = round(entry_price * shares, 4)

            # Taker-style Phase 2 orders must be explicitly confirmed as filled.
            if is_taker_style:
                filled, fill_price, fill_payload = await self._confirm_follow_taker_fill(
                    order_result=result,
                    order_id=pos.p2_order_id,
                    expected_size=shares,
                    fallback_price=entry_price,
                    allow_partial=True,   # For FOLLOW_TAKER_PARTIAL accept and track partials.
                )
                # How many shares actually filled this attempt
                actual_filled = self._reported_filled_size(fill_payload, shares)

                if not filled or actual_filled < 1e-6:
                    # Zero fill — try next attempt price, then give up
                    if attempt_idx + 1 < len(attempt_prices):
                        logger.info(
                            "BracketExecutor: Phase 2 FAK zero fill at {:.4f} — "
                            "retrying at {:.4f}",
                            entry_price, attempt_prices[attempt_idx + 1],
                        )
                        continue
                    pos.phase = BracketPhase.PHASE1_FILLED
                    if self._is_proven_runner(pos, x_cost):
                        logger.warning(
                            "BracketExecutor: Phase 2 not filled after submission  "
                            "asset={} status={} position_id={} — keeping rescue ceiling "
                            "discipline for proven runner",
                            pos.asset,
                            self._normalized_status(fill_payload),
                            pos.position_id,
                        )
                    else:
                        # Same as FOK-fail path: position is naked, arm ceiling bypass.
                        pos.rescue_deep_cross = True
                        logger.warning(
                            "BracketExecutor: Phase 2 not filled after submission  "
                            "asset={} status={} position_id={} — rescue_deep_cross armed",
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
                        "attempt_prices": attempt_prices,
                        "fill_payload": fill_payload,
                    })
                    return "NOT_FILLED"

                if actual_filled < shares * 0.999:
                    # Partial FAK fill — accumulate and retry on next tick
                    _prev_partial = float(pos.p2_partial_filled_shares or 0.0)
                    _prev_price   = float(pos.p2_partial_fill_price or 0.0)
                    _total_filled = _prev_partial + actual_filled
                    # Weighted average price across all partial fills
                    if _prev_partial > 0 and _prev_price > 0:
                        _wavg = round(
                            (_prev_partial * _prev_price + actual_filled * fill_price) / _total_filled, 4
                        )
                    else:
                        _wavg = fill_price
                    pos.p2_partial_filled_shares = round(_total_filled, 6)
                    pos.p2_partial_fill_price    = _wavg
                    pos.p2_price                 = entry_price   # record attempt price
                    pos.p2_last_attempt_ts       = 0.0           # reset → retry fires on next tick
                    pos.phase                    = BracketPhase.PHASE1_FILLED
                    pos.reversal_action_fill_price = round(_wavg, 6)
                    logger.info(
                        "BracketExecutor: Phase 2 FAK partial fill  "
                        "asset={}  filled={:.1f}/{:.1f}  total_partial={:.1f}  "
                        "fill_price={:.4f}  wavg={:.4f}  position_id={}",
                        pos.asset, actual_filled, shares, _total_filled,
                        fill_price, _wavg, pos.position_id,
                    )
                    self._audit({
                        "type": "PHASE2_PARTIAL_FILLED",
                        "position_id": pos.position_id,
                        "asset": pos.asset,
                        "filled_shares": round(actual_filled, 4),
                        "total_partial_shares": round(_total_filled, 4),
                        "target_shares": pos.p1_shares,
                        "fill_price": fill_price,
                        "wavg_price": _wavg,
                        "ts": time.time(),
                        "ts_iso": datetime.utcnow().isoformat() + "+00:00",
                    })
                    return "PARTIAL_FILLED"

                # Full fill (or close enough — within 0.1% tolerance)
                # If we had partial fills before, weight the average price
                _prev_partial = float(pos.p2_partial_filled_shares or 0.0)
                _prev_price   = float(pos.p2_partial_fill_price or 0.0)
                if _prev_partial > 0 and _prev_price > 0:
                    _total = _prev_partial + actual_filled
                    fill_price = round(
                        (_prev_partial * _prev_price + actual_filled * fill_price) / _total, 4
                    )
                pos.p2_fill_price = fill_price
                pos.p2_partial_filled_shares = 0.0   # clear — full fill recorded on p2_fill_price
                pos.p2_actual_filled_shares  = pos.p1_shares
                pos.p2_remaining_shares      = pos.p1_shares
                pos.p2_filled_at             = time.time()
                pos.p2_sell_ready            = False
                pos.phase = BracketPhase.BRACKET_COMPLETE
                pos.reversal_action_fill_price = round(fill_price, 6)
            else:
                # PASSIVE_LIMIT: order placed, will be confirmed later via poll
                # Phase stays PHASE2_PENDING until we verify
                # (Phase 2 PASSIVE_LIMIT poll is handled in _poll_phase2_fill)
                pos.p2_fill_price = 0.0

            # Order placed (and filled if FOLLOW_TAKER) — exit the retry loop.
            break

        if pos.phase == BracketPhase.PHASE2_PENDING and not pos.p2_order_id:
            pos.phase = BracketPhase.PHASE1_FILLED
            if phase2_budget_blocked:
                logger.info(
                    "BracketExecutor: Phase 2 skipped — no attempt cleared bracket budget  "
                    "asset={}  position_id={}",
                    pos.asset,
                    pos.position_id,
                )
                return "BUDGET_BLOCKED"
            return "NOT_ATTEMPTED"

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
            "attempt_context": attempt_context,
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
        if pos.phase == BracketPhase.BRACKET_COMPLETE:
            return "BRACKET_COMPLETE"
        return "ORDER_PLACED"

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
            pos.p2_remaining_shares = pos.p2_actual_filled_shares
            pos.p2_filled_at = time.time()
            pos.p2_sell_ready = False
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

    def _clear_rescue_sell_pending(self, pos: BracketPosition) -> None:
        pos.rescue_sell_pending_order_id = ""
        pos.rescue_sell_pending_shares = 0.0
        pos.rescue_sell_pending_price = 0.0

    def _apply_rescue_sell_fill(
        self,
        pos: BracketPosition,
        *,
        fill_price: float,
        fill_size: float,
        now_ts: float,
        source: str,
    ) -> None:
        filled_shares = round(min(max(fill_size, 0.0), float(pos.p1_shares)), 6)
        if filled_shares <= 1e-6:
            self._clear_rescue_sell_pending(pos)
            return

        entry = pos.p1_fill_price or pos.p1_price
        entry_cost = entry * (1.0 + taker_fee(entry, category="crypto price"))
        exit_proceeds = fill_price * (1.0 - taker_fee(fill_price, category="crypto price"))
        sell_pnl = round((exit_proceeds - entry_cost) * filled_shares, 4)
        remaining = round(max(0.0, float(pos.p1_shares) - filled_shares), 6)

        pos.actual_pnl_usd += sell_pnl
        pos.hard_exit_filled_shares = round(
            float(pos.hard_exit_filled_shares or 0.0) + filled_shares, 6
        )
        pos.hard_exit_fill_price = fill_price
        pos.hard_exit_reason = "RESCUE_SELL_EXIT"
        pos.rescue_filled_at = now_ts
        pos.p1_shares = remaining
        self._clear_rescue_sell_pending(pos)
        self._clear_rescue_sell_tracking(pos)

        self._audit({
            "type": "RESCUE_SELL_FILLED",
            "position_id": pos.position_id,
            "asset": pos.asset,
            "entry": round(entry, 4),
            "sell_fill_price": round(fill_price, 4),
            "sell_fill_size": round(filled_shares, 4),
            "pnl": sell_pnl,
            "remaining_shares": round(remaining, 4),
            "source": source,
            "execution_mode": self.execution_mode,
            "ts": now_ts,
            "ts_iso": datetime.utcnow().isoformat() + "+00:00",
        })

        if remaining <= 0.5:
            pos.p1_shares = 0.0
            pos.phase = BracketPhase.HARD_EXITED
            logger.info(
                "BracketExecutor: ✅ Rescue SELL complete  asset={}  sold@{:.4f}  "
                "size={:.2f}  pnl=${:.4f}  source={}  position_id={}",
                pos.asset, fill_price, filled_shares, sell_pnl, source, pos.position_id,
            )
        else:
            logger.info(
                "BracketExecutor: ⚡ Rescue SELL partial {:.2f} shares reconciled  "
                "asset={}  remaining={:.2f}  pnl=${:.4f}  source={}  position_id={}",
                filled_shares, pos.asset, remaining, sell_pnl, source, pos.position_id,
            )

    def _apply_rescue_buy_fill(
        self,
        pos: BracketPosition,
        *,
        entry: float,
        fill_price: float,
        fill_size: float,
        now_ts: float,
        source: str,
    ) -> None:
        applied_shares = round(
            min(max(fill_size, 0.0), max(0.0, float(pos.p1_shares) - float(pos.rescue_filled_shares))),
            6,
        )
        self._clear_rescue_buy_pending(pos)
        if applied_shares <= 1e-6:
            return

        pos.rescue_filled_shares += applied_shares
        pos.rescue_weighted_cost += fill_price * applied_shares

        self._audit({
            "type": "RESCUE_BUY_FILLED",
            "position_id": pos.position_id,
            "asset": pos.asset,
            "fill_price": round(fill_price, 4),
            "fill_shares": round(applied_shares, 4),
            "total_rescued": round(pos.rescue_filled_shares, 4),
            "target_shares": pos.p1_shares,
            "remaining": round(max(0.0, pos.p1_shares - pos.rescue_filled_shares), 4),
            "source": source,
            "execution_mode": self.execution_mode,
            "ts": now_ts,
            "ts_iso": datetime.utcnow().isoformat() + "+00:00",
        })

        logger.info(
            "BracketExecutor: ✅ Rescue fill  asset={}  "
            "fill={:.4f}  shares={:.2f}  total_rescued={:.2f}/{:.2f}  source={}  position_id={}",
            pos.asset, fill_price, applied_shares,
            pos.rescue_filled_shares, pos.p1_shares, source, pos.position_id,
        )

        if pos.rescue_filled_shares >= pos.p1_shares - 0.5:
            avg_rescue_price = pos.rescue_weighted_cost / pos.rescue_filled_shares
            max_loss_per_share = round(entry + avg_rescue_price - 1.0, 4)
            self._clear_rescue_sell_tracking(pos)

            logger.info(
                "BracketExecutor: 🔒 RESCUE COMPLETE — bracket locked  asset={}  "
                "entry={:.4f}  avg_rescue={:.4f}  bracket_cost={:.4f}  "
                "max_loss_per_share={:.4f}  shares={:.2f}  position_id={}",
                pos.asset, entry, avg_rescue_price,
                round(entry + avg_rescue_price, 4), max_loss_per_share,
                pos.rescue_filled_shares, pos.position_id,
            )

            pos.p2_fill_price = round(avg_rescue_price, 4)
            pos.p2_actual_filled_shares = pos.rescue_filled_shares
            pos.p2_remaining_shares = pos.rescue_filled_shares
            pos.p2_shares = pos.rescue_filled_shares
            pos.p2_filled_at = now_ts
            pos.p2_sell_ready = False
            pos.phase = BracketPhase.BRACKET_COMPLETE
            pos.rescue_filled_at = now_ts

            self._audit({
                "type": "RESCUE_COMPLETE",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "entry_price": entry,
                "avg_rescue_price": round(avg_rescue_price, 4),
                "bracket_cost": round(entry + avg_rescue_price, 4),
                "max_loss_per_share": max_loss_per_share,
                "p1_cost_usd": round(entry * pos.p1_shares, 4),
                "rescue_cost_usd": round(pos.rescue_weighted_cost, 4),
                "p1_shares": pos.p1_shares,
                "rescued_shares": round(pos.rescue_filled_shares, 4),
                "execution_mode": self.execution_mode,
                "ts": now_ts,
                "ts_iso": datetime.utcnow().isoformat() + "+00:00",
            })

    async def _poll_rescue_buy_pending(self, pos: BracketPosition) -> bool:
        client_order_id = pos.rescue_buy_pending_client_order_id
        if not client_order_id or not pos.p2_token_id:
            return False

        try:
            get_open_orders = getattr(self._client, "get_open_orders", None)
            open_orders = await get_open_orders() if callable(get_open_orders) else []
        except Exception as exc:
            logger.warning(
                "BracketExecutor: rescue buy pending open-order poll failed  asset={}  "
                "client_order_id={}  error={}  position_id={}",
                pos.asset, client_order_id, exc, pos.position_id,
            )
            return True

        for item in open_orders or []:
            if str(item.get("client_order_id") or "") != client_order_id:
                continue
            exchange_order_id = str(item.get("exchange_order_id") or "")
            status = str(item.get("status") or "").upper()
            filled_size = float(item.get("filled_size") or 0.0)
            if exchange_order_id and hasattr(self._client, "get_order_status"):
                try:
                    payload = await self._client.get_order_status(exchange_order_id)
                except Exception as exc:
                    logger.warning(
                        "BracketExecutor: rescue buy pending status poll failed  asset={}  "
                        "client_order_id={}  order_id={}  error={}  position_id={}",
                        pos.asset, client_order_id, exchange_order_id, exc, pos.position_id,
                    )
                    return True
                status = self._normalized_status(payload)
                filled_size = float(payload.get("filled_size") or 0.0)
                avg_price = float(payload.get("average_fill_price") or 0.0) or pos.rescue_buy_pending_price
                if ("MATCHED" in status or "FILLED" in status) and filled_size > 1e-6:
                    self._apply_rescue_buy_fill(
                        pos,
                        entry=pos.p1_fill_price or pos.p1_price,
                        fill_price=avg_price,
                        fill_size=filled_size,
                        now_ts=time.time(),
                        source="pending_status",
                    )
                    return False
                if status not in {"CANCELLED", "EXPIRED", "FAILED", "REJECTED"}:
                    return True
                self._clear_rescue_buy_pending(pos)
                return False

            if filled_size > 1e-6 and ("MATCHED" in status or "FILLED" in status):
                self._apply_rescue_buy_fill(
                    pos,
                    entry=pos.p1_fill_price or pos.p1_price,
                    fill_price=float(item.get("price") or pos.rescue_buy_pending_price or 0.0),
                    fill_size=filled_size,
                    now_ts=time.time(),
                    source="pending_open_order",
                )
                return False
            if status not in {"CANCELLED", "EXPIRED", "FAILED", "REJECTED"}:
                return True
            self._clear_rescue_buy_pending(pos)
            return False

        reconciled = await self._reconcile_ambiguous_phase1_submission(
            token_id=pos.p2_token_id,
            market_id="",
            client_order_id=client_order_id,
            min_shares=max(float(pos.rescue_buy_pending_shares or 0.0), 0.001),
            fallback_price=float(pos.rescue_buy_pending_price or 0.0),
        )
        if reconciled is not None:
            self._apply_rescue_buy_fill(
                pos,
                entry=pos.p1_fill_price or pos.p1_price,
                fill_price=float(reconciled.get("average_fill_price") or pos.rescue_buy_pending_price or 0.0),
                fill_size=float(reconciled.get("filled_size") or 0.0),
                now_ts=time.time(),
                source=str(reconciled.get("reconciled_source") or "pending_reconcile"),
            )
            return False

        # No open order and no reconciled position -> clear the latch and allow a future retry.
        self._clear_rescue_buy_pending(pos)
        return False

    async def _poll_rescue_sell_pending(self, pos: BracketPosition) -> bool:
        """Reconcile an ambiguous rescue sell before new exits or settlement run."""
        order_id = pos.rescue_sell_pending_order_id
        if not order_id:
            return False

        try:
            payload = await self._client.get_order_status(order_id)
        except Exception as exc:
            logger.warning(
                "BracketExecutor: rescue sell pending poll failed  asset={}  "
                "order_id={}  error={}  position_id={}",
                pos.asset, order_id, exc, pos.position_id,
            )
            return True

        status = self._normalized_status(payload)
        filled_size = float(payload.get("filled_size") or 0.0)
        remaining_size = float(payload.get("remaining_size") or 0.0)
        avg_price = float(payload.get("average_fill_price") or 0.0) or pos.rescue_sell_pending_price
        pending_shares = float(pos.rescue_sell_pending_shares or pos.p1_shares or 0.0)

        if ("MATCHED" in status or "FILLED" in status) and filled_size < 1e-6 and remaining_size <= 1e-6:
            logger.warning(
                "BracketExecutor: rescue sell pending MATCHED/FILLED with fill_size=0 — "
                "inferring full fill of {:.2f} shares  asset={}  order_id={}  position_id={}",
                pending_shares, pos.asset, order_id, pos.position_id,
            )
            filled_size = pending_shares

        if ("MATCHED" in status or "FILLED" in status) and filled_size > 1e-6:
            self._apply_rescue_sell_fill(
                pos,
                fill_price=avg_price,
                fill_size=filled_size,
                now_ts=time.time(),
                source="pending_poll",
            )
            return False

        if status in {"CANCELLED", "EXPIRED", "FAILED", "REJECTED"}:
            logger.info(
                "BracketExecutor: rescue sell pending cleared  asset={}  "
                "order_id={}  status={}  position_id={}",
                pos.asset, order_id, status, pos.position_id,
            )
            self._clear_rescue_sell_pending(pos)
            return False

        return True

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

            # Cancel any live resting stop-loss sell so it can't fill after settlement.
            if pos.stop_loss_resting_order_id:
                await self._cancel_order(pos.stop_loss_resting_order_id, pos, "window_close_stop_loss")
                pos.stop_loss_resting_order_id = ""
                pos.stop_loss_resting_posted_at = 0.0
                pos.stop_loss_resting_price = 0.0

            if pos.rescue_sell_pending_order_id:
                rescue_pending = await self._poll_rescue_sell_pending(pos)
                if rescue_pending and pos.rescue_sell_pending_order_id:
                    await self._cancel_order(pos.rescue_sell_pending_order_id, pos, "window_close_rescue_sell")
                    self._clear_rescue_sell_pending(pos)
                if pos.phase == BracketPhase.HARD_EXITED:
                    self._store_window_summary(pos)
                    continue
            if pos.rescue_buy_pending_client_order_id:
                await self._poll_rescue_buy_pending(pos)

            # ── Settle BRACKET_COMPLETE ───────────────────────────────────
            if pos.phase == BracketPhase.BRACKET_COMPLETE:
                pnl_yes, pnl_no = self._post_bracket_outcome_pnls(pos)
                if pos.outcome == "YES_WINS":
                    settle_pnl = pnl_yes
                elif pos.outcome == "NO_WINS":
                    settle_pnl = pnl_no
                else:
                    settle_pnl = min(pnl_yes, pnl_no)
                pos.actual_pnl_usd = round(settle_pnl, 4)
                # Terminal state — frees concurrency slot for next window
                pos.phase = BracketPhase.BRACKET_SETTLED
                logger.info(
                    "BracketExecutor: BRACKET SETTLED 🏆  asset={}  outcome={}  "
                    "pnl=${:.4f}  yes_pnl=${:.4f}  no_pnl=${:.4f}  position_id={}",
                    asset, pos.outcome, pos.actual_pnl_usd, pnl_yes, pnl_no, pos.position_id,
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

            _original_bet_correct = (
                (pos.momentum_side == "YES" and pos.outcome == "YES_WINS")
                or (pos.momentum_side == "NO"  and pos.outcome == "NO_WINS")
            ) if pos.outcome not in ("", "UNKNOWN") else None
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
                "p2_remaining_shares": pos.p2_remaining_shares,
                "p2_partial_filled_shares": pos.p2_partial_filled_shares,
                "p2_partial_fill_price":    pos.p2_partial_fill_price,
                "confidence_score": pos.confidence_score,
                "original_bet_correct": _original_bet_correct,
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
            pos.p2_remaining_shares       = pos.p2_actual_filled_shares
            pos.p2_filled_at              = time.time()
            pos.p2_sell_ready             = False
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

    # ── Resting stop-loss sell ────────────────────────────────────────────

    async def _check_stop_loss_resting(
        self,
        pos: BracketPosition,
        yes_bid: float,
        no_bid: float,
        yes_ask: float,
        no_ask: float,
    ) -> None:
        """Post a GTC sell at stop_price when mark falls there; cancel on recovery.

        Replaces the FOK ladder in _check_hard_exit when stop_loss_resting_enabled=True.
        A single resting order sits on the book so any buyer at that price fills us,
        just like manually selling on the Polymarket UI.  If the price recovers above
        stop_loss_cancel_recovery_price we cancel the order and keep holding.
        """
        if pos.phase == BracketPhase.HARD_EXITED:
            return
        if not pos.p1_sell_ready:
            return

        stop_price = float(getattr(self._cfg, "hard_exit_stop_price", 0.0) or 0.0)
        recovery_price = float(
            getattr(self._cfg, "stop_loss_cancel_recovery_price", stop_price + 0.08) or (stop_price + 0.08)
        )
        if stop_price <= 0:
            return

        sellable_bid = yes_bid if pos.momentum_side == "YES" else no_bid
        ask_fb       = yes_ask if pos.momentum_side == "YES" else no_ask
        mark         = sellable_bid if sellable_bid > 0 else ask_fb
        if mark <= 0:
            return

        # If a resting sell is already live, check for recovery cancel only
        if pos.stop_loss_resting_order_id:
            if mark >= recovery_price:
                logger.info(
                    "BracketExecutor: stop-loss resting sell CANCELLED — price recovered  "
                    "asset={}  mark={:.4f}  recovery_price={:.4f}  order_id={}  position_id={}",
                    pos.asset, mark, recovery_price,
                    pos.stop_loss_resting_order_id, pos.position_id,
                )
                await self._cancel_order(pos.stop_loss_resting_order_id, pos, "recovery")
                pos.stop_loss_resting_order_id = ""
                pos.stop_loss_resting_price = 0.0
                pos.stop_loss_resting_posted_at = 0.0
                self._audit({
                    "type": "STOP_LOSS_RESTING_CANCELLED",
                    "position_id": pos.position_id,
                    "asset": pos.asset,
                    "mark": round(mark, 4),
                    "recovery_price": round(recovery_price, 4),
                    "ts": time.time(),
                    "ts_iso": datetime.utcnow().isoformat() + "+00:00",
                })
            return  # either cancelled or still resting — no new order needed

        # No resting order yet — post one if mark hits stop
        if mark > stop_price:
            return

        seconds_to_close = pos.window_close_ts - time.time()
        if seconds_to_close <= 0:
            return

        logger.info(
            "BracketExecutor: posting resting stop-loss sell  asset={}  "
            "mark={:.4f}  stop_price={:.4f}  shares={:.1f}  position_id={}",
            pos.asset, mark, stop_price, pos.p1_shares, pos.position_id,
        )
        try:
            result = await self._client.place_sell_order(
                token_id=pos.p1_token_id,
                price=stop_price,
                size=pos.p1_shares,
                entry_style="GTC",
                client_order_id=f"{pos.position_id}-stop-resting",
            )
        except Exception as exc:
            logger.error(
                "BracketExecutor: resting stop-loss sell FAILED  asset={}  "
                "price={:.4f}  error={}  position_id={}",
                pos.asset, stop_price, exc, pos.position_id,
            )
            self._audit({
                "type": "STOP_LOSS_RESTING_FAILED",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "attempted_price": stop_price,
                "error": str(exc),
                "ts": time.time(),
                "ts_iso": datetime.utcnow().isoformat() + "+00:00",
            })
            return

        order_id = str(result.get("exchange_order_id") or "")
        pos.stop_loss_resting_order_id = order_id
        pos.stop_loss_resting_price = stop_price
        pos.stop_loss_resting_posted_at = time.time()
        self._audit({
            "type": "STOP_LOSS_RESTING_POSTED",
            "position_id": pos.position_id,
            "asset": pos.asset,
            "order_id": order_id,
            "stop_price": round(stop_price, 4),
            "recovery_price": round(recovery_price, 4),
            "mark": round(mark, 4),
            "shares": pos.p1_shares,
            "entry_price": round(pos.p1_fill_price or pos.p1_price, 4),
            "ts": time.time(),
            "ts_iso": datetime.utcnow().isoformat() + "+00:00",
        })

    async def _poll_stop_loss_resting(self, pos: BracketPosition) -> None:
        """Check fill status of the resting stop-loss sell each tick."""
        order_id = pos.stop_loss_resting_order_id
        if not order_id:
            return

        try:
            payload = await self._client.get_order_status(order_id)
        except Exception as exc:
            logger.warning(
                "BracketExecutor: stop-loss resting poll failed  asset={}  "
                "order_id={}  error={}  position_id={}",
                pos.asset, order_id, exc, pos.position_id,
            )
            return

        status = self._normalized_status(payload)
        filled_size = float(payload.get("filled_size") or 0.0)
        avg_price   = float(payload.get("average_fill_price") or 0.0) or pos.stop_loss_resting_price

        fully_filled = (
            status in {"FILLED", "MATCHED"}
            or (filled_size > 0 and filled_size >= pos.p1_shares - 0.5)
        )
        cancelled = status in {"CANCELLED", "EXPIRED", "FAILED"}

        if fully_filled:
            pos.stop_loss_resting_order_id = ""
            pos.stop_loss_resting_posted_at = 0.0
            pos.hard_exit_fill_price = avg_price
            pos.hard_exit_filled_shares = filled_size if filled_size > 0 else pos.p1_shares
            pos.hard_exit_reason = "STOP_LOSS_RESTING"
            pos.phase = BracketPhase.HARD_EXITED
            entry = pos.p1_fill_price or pos.p1_price
            FEE = 0.02
            realized = round(
                avg_price * pos.hard_exit_filled_shares * (1 - FEE)
                - entry * pos.p1_shares * (1 + FEE),
                4,
            )
            logger.info(
                "BracketExecutor: ✓ stop-loss resting sell FILLED  asset={}  "
                "fill_price={:.4f}  shares={:.1f}  realized_pnl={:.4f}  position_id={}",
                pos.asset, avg_price, pos.hard_exit_filled_shares, realized, pos.position_id,
            )
            self._audit({
                "type": "STOP_LOSS_RESTING_FILLED",
                "position_id": pos.position_id,
                "asset": pos.asset,
                "fill_price": round(avg_price, 4),
                "entry_price": round(entry, 4),
                "shares": pos.hard_exit_filled_shares,
                "realized_pnl": realized,
                "ts": time.time(),
                "ts_iso": datetime.utcnow().isoformat() + "+00:00",
            })

        elif cancelled:
            logger.info(
                "BracketExecutor: stop-loss resting sell expired/cancelled by exchange  "
                "asset={}  order_id={}  status={}  position_id={}",
                pos.asset, order_id, status, pos.position_id,
            )
            pos.stop_loss_resting_order_id = ""
            pos.stop_loss_resting_price = 0.0
            pos.stop_loss_resting_posted_at = 0.0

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
            "p2_remaining_shares": pos.p2_remaining_shares,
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
            "post_bracket_harvest_action": pos.post_bracket_harvest_action,
            # ── Tuning diagnostics ─────────────────────────────────────
            "signal_minutes_remaining": pos.signal_minutes_remaining,
            "p2_armed":          pos.safe_opposite_price > 0,
            "p2_breached":       pos.dipped_below_safe_price,
            "p2_resting_posted": pos.p2_resting_posted,
            # ── Peak momentum price (how far did price move in our favour) ──
            "peak_momentum_price": round(pos.peak_momentum_price, 4),
            "phase1_reached_momentum_price": round(pos.phase1_reached_momentum_price, 4),
            "phase2_reached_momentum_price": round(pos.phase2_reached_momentum_price, 4),
            "reversal_peak_momentum_price": round(pos.reversal_peak_momentum_price, 4),
            "reversal_momentum_price": round(pos.reversal_momentum_price, 4),
            "reversal_action": pos.reversal_action,
            "reversal_action_attempt_price": round(pos.reversal_action_attempt_price, 4),
            "reversal_action_fill_price": round(pos.reversal_action_fill_price, 4),
            # ── Confidence and bet result ───────────────────────────────
            "confidence_score": pos.confidence_score,
            "original_bet_correct": (
                (pos.momentum_side == "YES" and pos.outcome == "YES_WINS")
                or (pos.momentum_side == "NO"  and pos.outcome == "NO_WINS")
            ) if pos.outcome not in ("", "UNKNOWN") else None,
            # ── Rescue timing chain ─────────────────────────────────────
            "p1_filled_at":           pos.p1_filled_at,
            "rescue_threshold_hit_at": pos.rescue_threshold_hit_at,
            "rescue_triggered_at":    pos.rescue_triggered_at,
            "rescue_filled_at":       pos.rescue_filled_at,
            # ── Runner SOS / sell timing ────────────────────────────────
            "runner_sos_triggered":   bool(pos.runner_sos_triggered_at > 0 or pos.runner_sos_triggered),
            "runner_sos_reason":      pos.runner_sos_reason,
            "runner_sos_triggered_at": pos.runner_sos_triggered_at,
            "runner_sell_first_attempt_ts": pos.runner_sell_first_attempt_ts,
            "runner_sell_filled_at":  pos.runner_sell_filled_at,
        }
