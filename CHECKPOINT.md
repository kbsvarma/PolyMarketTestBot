# 🔖 Stable Shadow Checkpoint — `stable-shadow-v1`

**Date:** March 24, 2026
**Bot state:** Shadow-live (simulated fills against live Polymarket books)
**Tag:** `stable-shadow-v1`

---

## 📊 Performance at Checkpoint

| Metric | Value |
|--------|-------|
| Total settled brackets | 168 |
| Win / Loss | 87 / 81 (52%) |
| Cumulative shadow PnL | **-$6.87** (recovering — last session +$1.18) |
| Avg winning bracket | $0.87/bracket |
| Avg losing bracket | -$1.17/bracket |
| Profitable brackets (≤0.95) | 68 → **+$58.83 total** |
| Rescue brackets (>1.06) | 70 → **-$87.40 total** |

The profit engine is healthy — 68 profitable brackets at avg +$0.87. Losses are driven entirely by rescue whipsaws in choppy conditions.

---

## ✅ What's Working

- **Phase 2 peak-reversal mode** fires reliably in trending conditions. During Mar 23 04:00–16:00 ET: 27 wins, 0 losses, zero whipsaws, +$30+.
- **Entry cap at 0.65** eliminates the catastrophic 0.70–0.80 entry class that used to produce -$1.50 to -$2.40 brackets.
- **Confidence tiering (5/10/15 shares)** is live and collecting data. Low-confidence signals capped at 5 shares.
- **Window report** shows confidence score, original bet result, and rescue timing chain for every signal.
- **BTC early rescue** fires before Polymarket reprices on genuine adverse moves.

---

## ⚙️ Key Config at Checkpoint (`polymarket_btc_5m` profile)

```yaml
# Entry
entry_range_high: 0.65
phase2_max_entry_price: 0.65

# Phase 2
phase2_peak_reversal_mode: true
phase2_peak_reversal_cents: 0.03         # buy NO when YES falls 3c from peak
phase2_min_locked_profit_per_share: 0.01 # arm Phase 2 at ≥1c/share profit [RECENT FIX]

# Rescue — Polymarket trigger
rescue_trigger_drop_cents: 0.08          # 8c drop triggers rescue
rescue_confirm_seconds: 1.0
rescue_max_no_price: 0.65

# BTC early rescue
btc_rescue_early_enabled: true
btc_rescue_min_hold_seconds: 5.0         # [A] 5s breathing room — was 1.0 (caused 3.8s whipsaws)
btc_rescue_lookback_seconds: 0.75
btc_rescue_min_net_move_pct: 0.0003      # [B] $21/0.75s required — was 0.0001 ($7, too sensitive)

# Overnight chop guard
overnight_chop_guard_enabled: true
overnight_chop_start_hour_et: 0          # midnight ET
overnight_chop_end_hour_et: 6            # 6am ET
overnight_chop_max_shares: 5             # [C] cap 5 shares overnight

# Confidence tiers
confidence_shares_low: 5                 # score 1-4
confidence_shares_mid: 10                # score 5-7
confidence_shares_high: 15               # score 8-10
confidence_tier_low_max: 4
confidence_tier_high_min: 8
```

---

## 🔧 The Three Fixes Applied at This Checkpoint

| Fix | Change | Why |
|-----|--------|-----|
| **[A] BTC rescue hold time** | `1.0s → 5.0s` | At 1–4s after fill, market hasn't established direction. 3.8s whipsaw seen in 7:30 window where bet was correct but rescue fired and lost. |
| **[B] BTC rescue sensitivity** | `0.0001% → 0.0003%` | $7 adverse BTC move was single-tick noise. Tripling to $21 ensures BTC is genuinely moving against the position. |
| **[C] Overnight chop guard** | Cap 5 shares midnight–6am ET | Mar 23 23:00 = -$10.49 (0W/7L), Mar 24 01:00 = -$5.47 (4W/8L). Both hours = 100% whipsaw rate. Capping shares halves overnight exposure. |

Also applied at checkpoint (but same session):
- `phase2_min_locked_profit_per_share: 0.05 → 0.01` — Phase 2 now arms at YES ≥ 1c above entry instead of 5c, giving it a chance to lock small profits before rescue fires.
- Window report distinguishes `⚡ BTC Rescue closed bracket` from `✅ Safe level reclaimed`.

---

## 🚨 How to Know If You Need to Return Here

Return to this checkpoint if **any** of the following appear over a 20+ window sample:

| Signal | Threshold | Action |
|--------|-----------|--------|
| Win rate drops below | **40%** | Investigate signal quality / entry range |
| Avg losing bracket cost rises above | **1.12** | Rescue is firing too late — check trigger/confirm |
| Whipsaw rate (bet correct + loss) rises above | **50%** | BTC rescue too sensitive — raise `btc_rescue_min_net_move_pct` |
| Overnight hours (0–6am ET) losses > 2× daytime rate | Any | Re-evaluate overnight guard or disable overnight trading entirely |
| Rescue fires in < 5 seconds after fill | Any | Check `btc_rescue_min_hold_seconds` wasn't lowered |

---

## 🔄 To Restore This State

```bash
git checkout stable-shadow-v1 -- config.yaml src/bracket_executor.py src/config.py src/window_report.py src/crypto_direction_signal.py src/models.py
```

Or to view what changed since the checkpoint:
```bash
git diff stable-shadow-v1
```

---

## 📋 What to Validate Before Going Live

- [ ] Accumulate 30+ high-confidence (score 8–10) windows in shadow mode
- [ ] Confirm overnight guard fires: log shows `🌙 Overnight chop guard active`
- [ ] Confirm Phase 2 arms earlier: windows with YES bouncing to 0.59 should show `safe level reclaimed` with NO < 0.42
- [ ] Whipsaw rate in next 50 windows should be < 30% (was 60% pre-fixes)
- [ ] Shadow PnL positive over any rolling 20-window period

---

# 🔖 Runner Checkpoint — `runner-resting-stop-v1`

**Date:** March 30, 2026  
**Scope:** `polymarket_btc_5m_runner` live runner  
**Purpose:** clean rollback point for the sell-only runner with balance-aware resting stops

## Core Runner Philosophy

- No profitable-runner reversal exits.
- No opposite-side brackets / hedges.
- Only loss-side SOS and final hard backstop behavior.
- Winners are allowed to run to settlement unless the trade becomes a true loser.

## Active Runner Exit Model

- **Normal SOS:** `entry - 0.15`
- **Resting stop armed:** `3c` above the SOS line
- **Resting stop posted:** at the actual SOS price
- **Recovery cancel:** cancel the resting stop if price recovers `5c` above the SOS line
- **Escalation:** if the resting stop is still unfilled after `1.5s` once fully breached, escalate into sweep sell
- **Runner sell readiness:** based on actual visible/spendable token state, not the old 120s runner timer

## Active Runner Entry / Execution

```yaml
profile: polymarket_btc_5m_runner
phase1_shares: 3.0
confidence_shares_low: 3.0
confidence_shares_mid: 3.0
confidence_shares_high: 3.0
entry_range_low: 0.54
entry_range_high: 0.64
stretch_entry_range_high: 0.64
phase1_max_chase_cents: 0.02
phase1_follow_taker_retry_attempts: 2
runner_stop_loss_cents: 0.15
runner_stop_loss_resting_enabled: true
runner_stop_loss_resting_arm_cents: 0.03
runner_stop_loss_resting_recovery_cents: 0.05
runner_stop_loss_resting_max_wait_seconds: 1.5
```

## Important Execution Fixes Included

- Resting runner stop is **balance-aware**:
  - if Polymarket reports `balance: ...` lower than requested size
  - repost immediately at the smaller spendable size
  - do not waste multiple loops failing at nominal size
- Sweep sell is also balance-aware and shrinks to reported available balance.
- Runner no longer uses profitable `PROOF_LOSS_SOS` style exits.

## Candidate Filter Checkpoint

These are the next filters to restore if we want to improve selection without
changing the current runner exit model:

- **Minimum confidence:** `>= 4`
- **Maximum entry price:** `<= 0.59`

On the recent sample this pair:

- removed **5 recent losers**
- removed **0 recent winners**
- improved the sample from about **`+$0.25`** to about **`+$2.73`**

## What This Checkpoint Is Good For

- Downside now clusters around roughly **`-$0.46` to `-$0.49`** instead of the older collapse-to-`0.20s` behavior.
- Recent full winners still reach roughly **`+$1.3` to `+$1.45`**.
- This is the current baseline if we want to test entry filters next instead of more exit surgery.
