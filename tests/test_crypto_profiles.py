from pathlib import Path

from src.config import apply_crypto_direction_profile, load_config


ROOT = Path(__file__).resolve().parents[1]


def test_btc_15m_profile_overrides_crypto_lane_without_mutating_base() -> None:
    config = load_config(ROOT / "config.yaml")

    assert config.crypto_direction.window_duration_seconds == 300
    assert config.crypto_direction.btc.slug_prefix == "btc-updown-5m"
    assert config.crypto_direction.window_report_path == "logs/window_report.md"


def test_polymarket_btc_5m_instance_profile_has_isolated_logs() -> None:
    config = load_config(ROOT / "config.yaml")
    profiled = apply_crypto_direction_profile(config, "polymarket_btc_5m")

    assert profiled.crypto_direction.venue == "polymarket"
    assert profiled.crypto_direction.instance_name == "polymarket_btc_5m"
    assert profiled.crypto_direction.window_duration_seconds == 300
    # entry range — raised from 0.45 to 0.51 (sub-0.51 entries have disproportionate rescue risk)
    assert profiled.crypto_direction.entry_range_low == 0.51
    assert profiled.crypto_direction.entry_range_high == 0.57
    assert profiled.crypto_direction.entry_core_range_high == 0.56
    assert profiled.crypto_direction.stretch_entry_range_high == 0.57
    assert profiled.crypto_direction.continuation_max_momentum_price == 0.57
    assert profiled.crypto_direction.phase1_skip_depth_precheck is False
    assert profiled.crypto_direction.entry_filter_enabled is False
    assert profiled.crypto_direction.entry_filter_shadow_logging_enabled is True
    assert profiled.crypto_direction.signal_event_log_path == "logs/crypto_signal_events_pm_btc_5m.jsonl"
    assert profiled.crypto_direction.window_report_path == "logs/window_report_pm_btc_5m.md"
    assert profiled.crypto_direction.bracket_audit_log_path == "logs/bracket_trades_pm_btc_5m.jsonl"
    assert profiled.crypto_direction.phase0_early_hedge_enabled is False
    assert profiled.crypto_direction.phase0_early_hedge_buffer_cents == 0.06
    assert profiled.crypto_direction.phase0_early_hedge_min_floor_per_share == -0.10
    assert profiled.crypto_direction.phase2_entry_style == "FOLLOW_TAKER_PARTIAL"
    assert profiled.crypto_direction.phase2_reversal_budget_ladder_enabled is True
    assert profiled.crypto_direction.phase2_reversal_flat_floor_per_share == 0.0
    assert profiled.crypto_direction.phase2_reversal_safe_loss_floor_per_share == -0.05
    assert profiled.crypto_direction.phase2_reversal_ideal_loss_floor_per_share == -0.03
    # reversal thresholds — raised to reduce premature winner-clipping
    assert profiled.crypto_direction.phase2_safe_peak_reversal_cents == 0.025
    assert profiled.crypto_direction.phase2_ideal_peak_reversal_cents == 0.04
    assert profiled.crypto_direction.rescue_budget_min_floor_per_share == -0.08
    assert profiled.crypto_direction.rescue_emergency_budget_min_floor_per_share == -0.10
    assert profiled.crypto_direction.rescue_catastrophe_budget_min_floor_per_share == -0.15
    assert profiled.crypto_direction.rescue_pre_sell_catastrophe_max_loss_per_share == 0.25
    assert profiled.crypto_direction.rescue_pre_sell_catastrophe_min_improvement_per_share == 0.10
    # runner strategy flags must default to old-profile behaviour
    assert profiled.crypto_direction.phase2_harvest_enabled is True
    assert profiled.crypto_direction.rescue_phase0_only is False


def test_polymarket_btc_15m_profile_uses_bounded_reversal_design() -> None:
    config = load_config(ROOT / "config.yaml")
    profiled = apply_crypto_direction_profile(config, "polymarket_btc_15m")

    assert profiled.crypto_direction.venue == "polymarket"
    assert profiled.crypto_direction.instance_name == "polymarket_btc_15m"
    assert profiled.crypto_direction.window_duration_seconds == 900
    assert profiled.crypto_direction.entry_range_low == 0.54
    assert profiled.crypto_direction.entry_range_high == 0.58
    assert profiled.crypto_direction.phase0_early_hedge_enabled is True
    assert profiled.crypto_direction.phase0_early_hedge_buffer_cents == 0.08
    assert profiled.crypto_direction.phase2_entry_style == "FOLLOW_TAKER_PARTIAL"
    assert profiled.crypto_direction.phase2_peak_reversal_mode is True
    assert profiled.crypto_direction.phase2_peak_reversal_cents == 0.04
    assert profiled.crypto_direction.phase2_virtual_arm_from_peak_enabled is True
    assert profiled.crypto_direction.entry_filter_skip_lag_model is False
    assert profiled.crypto_direction.phase2_budget_min_floor_per_share == 0.03
    assert profiled.crypto_direction.rescue_budget_min_floor_per_share == -0.08
    assert profiled.crypto_direction.rescue_emergency_budget_min_floor_per_share == -0.10
    assert profiled.crypto_direction.rescue_catastrophe_budget_min_floor_per_share == -0.15
    assert profiled.crypto_direction.rescue_emergency_pre_sell_cap == 0.55
    assert profiled.crypto_direction.rescue_pre_sell_catastrophe_cap == 0.60
    assert profiled.crypto_direction.signal_event_log_path == "logs/crypto_signal_events_pm_btc_15m.jsonl"
    assert profiled.crypto_direction.window_report_path == "logs/window_report_pm_btc_15m.md"
    assert profiled.crypto_direction.bracket_audit_log_path == "logs/bracket_trades_pm_btc_15m.jsonl"


def test_polymarket_btc_1h_profile_uses_sell_first_hourly_design() -> None:
    config = load_config(ROOT / "config.yaml")
    profiled = apply_crypto_direction_profile(config, "polymarket_btc_1h")

    assert profiled.crypto_direction.venue == "polymarket"
    assert profiled.crypto_direction.instance_name == "polymarket_btc_1h"
    assert profiled.crypto_direction.window_duration_seconds == 3600
    assert profiled.crypto_direction.btc.slug_prefix == "btc-updown-1h"
    assert profiled.crypto_direction.time_gate_minutes == 10.0
    assert profiled.crypto_direction.entry_range_low == 0.54
    assert profiled.crypto_direction.entry_range_high == 0.58
    assert profiled.crypto_direction.phase0_early_hedge_enabled is True
    assert profiled.crypto_direction.phase0_early_hedge_buffer_cents == 0.08
    assert profiled.crypto_direction.phase2_entry_style == "FOLLOW_TAKER_PARTIAL"
    assert profiled.crypto_direction.phase2_peak_reversal_mode is True
    assert profiled.crypto_direction.phase2_peak_reversal_cents == 0.05
    assert profiled.crypto_direction.runner_profit_lock_min_favorable_cents == 0.12
    assert profiled.crypto_direction.runner_profit_lock_giveback_cents == 0.06
    assert profiled.crypto_direction.signal_confirmation_delay_seconds == 90.0
    assert profiled.crypto_direction.signal_confirmation_min_minutes_remaining == 10.0
    assert profiled.crypto_direction.max_concurrent_brackets == 1
    assert profiled.crypto_direction.max_entries_per_window == 1
    assert profiled.crypto_direction.rescue_trigger_drop_cents == 0.12
    assert profiled.crypto_direction.rescue_emergency_pre_sell_cap == 0.50
    assert profiled.crypto_direction.rescue_pre_sell_catastrophe_cap == 0.55
    assert profiled.crypto_direction.signal_event_log_path == "logs/crypto_signal_events_pm_btc_1h.jsonl"
    assert profiled.crypto_direction.window_report_path == "logs/window_report_pm_btc_1h.md"
    assert profiled.crypto_direction.bracket_audit_log_path == "logs/bracket_trades_pm_btc_1h.jsonl"


def test_kalshi_15m_profile_is_ready_for_runtime() -> None:
    config = load_config(ROOT / "config.yaml")
    profiled = apply_crypto_direction_profile(config, "kalshi_btc_15m")

    assert profiled.crypto_direction.venue == "kalshi"
    assert profiled.crypto_direction.instance_name == "kalshi_btc_15m"
    assert profiled.crypto_direction.window_duration_seconds == 900
    assert profiled.crypto_direction.btc.slug_prefix == "KXBTC15M"
    assert profiled.crypto_direction.time_gate_minutes == 10.0
    assert profiled.crypto_direction.entry_range_high == 0.61
    assert profiled.crypto_direction.track_eth is False
    assert profiled.crypto_direction.signal_event_log_path == "logs/crypto_signal_events_kalshi_btc_15m.jsonl"

    profiled = apply_crypto_direction_profile(config, "btc_15m")

    assert profiled.crypto_direction.instance_name == "btc_15m"
    assert profiled.crypto_direction.window_duration_seconds == 900
    assert profiled.crypto_direction.btc.slug_prefix == "btc-updown-15m"
    assert profiled.crypto_direction.track_btc is True
    assert profiled.crypto_direction.track_eth is False
    assert profiled.crypto_direction.time_gate_minutes == 2.0
    assert profiled.crypto_direction.entry_range_low == 0.54
    assert profiled.crypto_direction.entry_range_high == 0.58
    assert profiled.crypto_direction.phase0_early_hedge_enabled is True
    assert profiled.crypto_direction.phase2_entry_style == "FOLLOW_TAKER_PARTIAL"
    assert profiled.crypto_direction.entry_filter_skip_lag_model is False
    assert profiled.crypto_direction.rescue_emergency_budget_min_floor_per_share == -0.10
    assert profiled.crypto_direction.rescue_catastrophe_budget_min_floor_per_share == -0.15
    assert profiled.crypto_direction.signal_event_log_path == "logs/crypto_signal_events_15m.jsonl"
    assert profiled.crypto_direction.window_report_path == "logs/window_report_15m.md"
    assert profiled.crypto_direction.bracket_audit_log_path == "logs/bracket_trades_15m.jsonl"

    profiled = apply_crypto_direction_profile(config, "btc_1h")

    assert profiled.crypto_direction.instance_name == "btc_1h"
    assert profiled.crypto_direction.window_duration_seconds == 3600
    assert profiled.crypto_direction.btc.slug_prefix == "btc-updown-1h"
    assert profiled.crypto_direction.track_btc is True
    assert profiled.crypto_direction.track_eth is False
    assert profiled.crypto_direction.time_gate_minutes == 10.0
    assert profiled.crypto_direction.entry_range_low == 0.54
    assert profiled.crypto_direction.entry_range_high == 0.58
    assert profiled.crypto_direction.phase0_early_hedge_enabled is True
    assert profiled.crypto_direction.phase2_entry_style == "FOLLOW_TAKER_PARTIAL"
    assert profiled.crypto_direction.signal_confirmation_delay_seconds == 90.0
    assert profiled.crypto_direction.signal_event_log_path == "logs/crypto_signal_events_1h.jsonl"
    assert profiled.crypto_direction.window_report_path == "logs/window_report_1h.md"
    assert profiled.crypto_direction.bracket_audit_log_path == "logs/bracket_trades_1h.jsonl"

    # Base 5m lane remains unchanged.
    assert config.crypto_direction.window_duration_seconds == 300
    assert config.crypto_direction.btc.slug_prefix == "btc-updown-5m"
    assert config.crypto_direction.window_report_path == "logs/window_report.md"


def test_polymarket_btc_5m_runner_inherits_5m_and_overrides_runner_flags() -> None:
    """
    Runner profile must:
    - inherit ALL polymarket_btc_5m values (not base-defaults)
    - have a unique instance_name and isolated log paths
    - set all runner strategy flags correctly
    - leave old-profile runner flags at their defaults (no cross-contamination)
    """
    config = load_config(ROOT / "config.yaml")
    runner = apply_crypto_direction_profile(config, "polymarket_btc_5m_runner").crypto_direction

    # ── Identity / isolation ──────────────────────────────────────────────
    assert runner.instance_name == "polymarket_btc_5m_runner"
    assert runner.signal_event_log_path == "logs/crypto_signal_events_pm_btc_5m_runner.jsonl"
    assert runner.evaluation_log_path == "logs/crypto_signal_evaluations_pm_btc_5m_runner.jsonl"
    assert runner.window_report_path == "logs/window_report_pm_btc_5m_runner.md"
    assert runner.shadow_execution_log_path == "logs/bracket_trades_pm_btc_5m_runner.jsonl"
    assert runner.bracket_audit_log_path == "logs/bracket_trades_pm_btc_5m_runner.jsonl"

    # ── Runner entry band / inherited base values ────────────────────────
    # Runner intentionally overrides the inherited 5m band and must stay inside
    # the stricter live lane we want now.
    assert runner.report_shares == 5.0
    assert runner.phase1_shares == 5.0
    assert runner.phase1_shares_strong == 5.0
    assert runner.phase1_shares_weak == 5.0
    assert runner.phase1_shares == 5.0
    assert runner.confidence_shares_low == 5.0
    assert runner.confidence_shares_mid == 5.0
    assert runner.confidence_shares_high == 5.0
    assert runner.phase1_liquidity_fallback_shares == 3.0
    assert runner.entry_range_low == 0.54,   "runner must not buy below 54c"
    assert runner.entry_range_high == 0.59,  "runner must cap entries at 59c"
    assert runner.rescue_trigger_drop_cents == 0.20, "must inherit 5m rescue_trigger_drop_cents, not base 0.06"
    assert runner.window_duration_seconds == 300
    assert runner.venue == "polymarket"
    assert runner.phase2_entry_style == "FOLLOW_TAKER_PARTIAL"
    # phase2_peak_reversal_mode is explicitly disabled in runner: no reversal buy should fire
    assert runner.phase2_peak_reversal_mode is False, \
        "runner must disable peak_reversal_mode — no Phase 2 reversal buys in hold-to-settlement strategy"
    assert runner.phase2_safe_peak_reversal_cents == 0.025
    assert runner.phase2_ideal_peak_reversal_cents == 0.04

    # ── Runner strategy flags — overridden ───────────────────────────────
    assert runner.phase2_enabled is False, \
        "runner must set phase2_enabled=false — gates _execute_phase2_harvest so no harvest fires"
    assert runner.phase2_harvest_enabled is False,      "harvest must be disabled in runner profile"
    assert runner.phase2_peak_reversal_mode is False,   "peak reversal mode must be off — no reversal buys"
    assert runner.phase2_resting_limit_enabled is False, "resting limit must be off in runner profile"
    assert runner.phase0_early_hedge_enabled is False,  "runner must disable phase0 bracketing entirely"
    assert runner.rescue_phase0_only is False,          "rescue must NOT be Phase-0-only in runner profile — rescue must stay active while sells are locked"
    assert runner.runner_profit_lock_enabled is False,  "profit lock must be off in runner profile"
    assert runner.crossback_stop_buffer == 99.0, \
        "crossback must be definitively disabled (99.0 = never triggers, not just 'effectively' 0.70)"
    assert runner.btc_phase2_reversal_enabled is False, "BTC phase2 reversal must be off"
    assert runner.entry_filter_enabled is True, \
        "runner should enforce the current confidence floor"
    assert runner.entry_filter_skip_lag_model is False, \
        "runner should not re-enable the old lag-model veto"
    assert runner.entry_filter_max_gap_to_ceiling == 0.0, \
        "runner should not re-enable the old gap-to-ceiling veto"
    assert runner.entry_filter_min_minutes_remaining == 0.0, \
        "runner should not re-enable the old time gate via entry filter"
    assert runner.entry_filter_check_ema_trend is False, \
        "runner should not re-enable the EMA-contra veto in this checkpoint"
    assert runner.entry_filter_min_confidence_score == 4, \
        "runner must enforce confidence >= 4"
    assert runner.phase1_max_chase_cents == 0.02, \
        "smoke-test runner should allow up to 2c of bounded retry inside the entry band"
    assert runner.safe_y_emergency_rescue_enabled is False  # off by default
    assert runner.safe_y_emergency_collapse_cents == 0.12
    assert runner.safe_y_emergency_max_loss_per_share == 0.20
    assert runner.time_gate_minutes == 0.0, \
        "smoke-test runner must not enforce a time gate"
    assert runner.window_settle_seconds == 0.0, \
        "smoke-test runner must evaluate immediately at window open"
    assert runner.chop_min_score == 0.01, \
        "runner should block the dead 0.0 chop windows in this checkpoint"
    assert runner.btc.min_asset_move_pct == 0.0, \
        "smoke-test runner must not require a BTC move before it can fire"
    assert runner.btc_trend_filter_enabled is False, \
        "smoke-test runner must not block on short-term BTC trend"
    assert runner.immediate_band_entry_enabled is True
    assert runner.immediate_band_entry_low == 0.54
    assert runner.immediate_band_entry_high == 0.59
    assert runner.phase1_max_chase_cents == 0.02
    assert runner.phase1_follow_taker_retry_attempts == 2
    assert runner.runner_stop_loss_cents == 0.15, \
        "runner must use dynamic stop = entry - 15c, not a fixed 0.50 floor"
    assert runner.runner_stop_loss_grace_seconds == 5.0, \
        "runner dynamic stop needs a short fill-noise grace before it arms"
    assert runner.runner_stop_loss_resting_enabled is True, \
        "runner should arm a resting stop-loss sell near the SOS zone"
    assert runner.runner_stop_loss_resting_arm_cents == 0.05, \
        "runner should arm the resting stop earlier above the true stop"
    assert runner.runner_stop_loss_resting_recovery_cents == 0.07, \
        "runner should cancel the resting stop if price recovers meaningfully"
    assert runner.runner_stop_loss_resting_max_wait_seconds == 1.5, \
        "runner should only wait briefly before escalating from resting stop to sweep"
    assert runner.runner_stop_loss_resting_min_shares == 5.0, \
        "runner should reserve the resting GTC stop for 5-share entries only"
    assert runner.runner_catastrophic_giveback_enabled is True, \
        "runner should carry a narrow catastrophic giveback guard for outsized winners"
    assert runner.runner_catastrophic_min_favorable_cents == 0.12
    assert runner.runner_catastrophic_giveback_cents == 0.10
    assert runner.runner_catastrophic_proof_buffer_cents == 0.0
    assert runner.runner_peak_giveback_cents == 0.0, \
        "runner must not use peak-giveback reversal exits"

    # ── Legacy hard-exit knobs remain but runner state machine owns exits ──
    assert runner.hard_exit_final_seconds == 0, \
        "FINAL_30S_LOSS must be disabled in runner profile (hard_exit_final_seconds=0)"
    assert runner.proven_runner_hard_exit_confirm_seconds == 0, \
        "legacy runner hard-exit confirm should remain 0 even though the dynamic runner stop owns exits"
    assert runner.proven_runner_hard_exit_enabled is True, \
        "legacy proven-runner gate remains configured, but the runner state machine owns exits"
    assert runner.proven_runner_hard_exit_catastrophic_stop == 0.40

    # ── Old profile is not mutated ────────────────────────────────────────
    old = apply_crypto_direction_profile(config, "polymarket_btc_5m").crypto_direction
    assert old.phase2_harvest_enabled is True,   "old profile must not be affected"
    assert old.rescue_phase0_only is False,      "old profile must not be affected"
    assert old.entry_filter_enabled is False,    "old profile must not be affected"
    assert old.entry_filter_min_confidence_score == 4, "old profile confidence floor must remain unchanged"
    assert old.hard_exit_final_seconds == 30,    "old profile final-window sell must be unchanged"
    assert old.instance_name == "polymarket_btc_5m"
    assert old.bracket_audit_log_path == "logs/bracket_trades_pm_btc_5m.jsonl"

    # Base 5m lane remains unchanged.
    assert config.crypto_direction.window_duration_seconds == 300
    assert config.crypto_direction.btc.slug_prefix == "btc-updown-5m"
    assert config.crypto_direction.window_report_path == "logs/window_report.md"
