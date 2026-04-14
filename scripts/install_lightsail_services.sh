#!/usr/bin/env bash
set -euo pipefail

# This installer is intentionally idempotent:
# - safe to rerun after code pulls
# - safe to rerun after env updates
# - safe to use for paper-first bring-up before enabling live
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SYSTEMD_DIR="${SYSTEMD_DIR:-/etc/systemd/system}"
INSTALL_APT="${INSTALL_APT:-true}"
START_PAPER="${START_PAPER:-false}"
ENABLE_PAPER="${ENABLE_PAPER:-true}"
ENABLE_DASHBOARD="${ENABLE_DASHBOARD:-true}"
ENABLE_RSI5_PAPER="${ENABLE_RSI5_PAPER:-$ENABLE_PAPER}"
ENABLE_RSI15_PAPER="${ENABLE_RSI15_PAPER:-$ENABLE_PAPER}"
ENABLE_RSI5_LIVE="${ENABLE_RSI5_LIVE:-false}"
START_RSI5_PAPER="${START_RSI5_PAPER:-$START_PAPER}"
START_RSI15_PAPER="${START_RSI15_PAPER:-$START_PAPER}"
START_RSI5_LIVE="${START_RSI5_LIVE:-false}"
START_DASHBOARD="${START_DASHBOARD:-$START_PAPER}"

if [[ "$(id -u)" -eq 0 ]]; then
  default_user="${SUDO_USER:-root}"
else
  default_user="$(id -un)"
fi

SERVICE_USER="${SERVICE_USER:-$default_user}"
SERVICE_GROUP="${SERVICE_GROUP:-$(id -gn "$SERVICE_USER")}"

sudo_if_needed() {
  # Allow the script to run both as root and as a normal SSH user without
  # duplicating every privileged command at the callsite.
  if [[ "$(id -u)" -eq 0 ]]; then
    "$@"
  else
    sudo "$@"
  fi
}

render_unit() {
  local source_path="$1"
  local target_name="$2"

  # We keep service templates in-repo and render only the few machine-specific
  # values we need on the target host: root path, service user, and group.
  sed \
    -e "s|__BOT_ROOT__|$ROOT|g" \
    -e "s|__BOT_USER__|$SERVICE_USER|g" \
    -e "s|__BOT_GROUP__|$SERVICE_GROUP|g" \
    "$source_path" | sudo_if_needed tee "$SYSTEMD_DIR/$target_name" >/dev/null
}

if [[ "$INSTALL_APT" == "true" ]]; then
  # Lightsail instances are fresh Ubuntu boxes, so we bootstrap the minimal
  # operator toolchain here rather than assuming anything beyond the base OS.
  sudo_if_needed apt-get update
  sudo_if_needed apt-get install -y python3 python3-venv python3-pip git curl jq
fi

# The service scripts expect a repo-local virtualenv so deploy/restart behavior
# stays deterministic and does not depend on system Python packages.
python3 -m venv "$ROOT/.venv"
"$ROOT/.venv/bin/pip" install --upgrade pip setuptools wheel
"$ROOT/.venv/bin/pip" install -r "$ROOT/requirements.txt"

chmod +x \
  "$ROOT/scripts/run_rsi_bot_service.sh" \
  "$ROOT/scripts/run_polymarket_dashboard.sh" \
  "$ROOT/scripts/install_lightsail_services.sh"

render_unit "$ROOT/deploy/systemd/polymarket-rsi-bot@.service" "polymarket-rsi-bot@.service"
render_unit "$ROOT/deploy/systemd/polymarket-dashboard.service" "polymarket-dashboard.service"

sudo_if_needed systemctl daemon-reload

# Enable/start behavior is separated on purpose:
# - enable controls boot persistence
# - start/restart controls whether the lane comes up immediately in this shell
if [[ "$ENABLE_RSI5_PAPER" == "true" ]]; then
  sudo_if_needed systemctl enable polymarket-rsi-bot@rsi5-paper.service
fi

if [[ "$ENABLE_RSI15_PAPER" == "true" ]]; then
  sudo_if_needed systemctl enable polymarket-rsi-bot@rsi15-paper.service
fi

if [[ "$ENABLE_RSI5_LIVE" == "true" ]]; then
  sudo_if_needed systemctl enable polymarket-rsi-bot@rsi5-live.service
fi

if [[ "$ENABLE_DASHBOARD" == "true" ]]; then
  sudo_if_needed systemctl enable polymarket-dashboard.service
fi

if [[ "$START_RSI5_PAPER" == "true" ]]; then
  sudo_if_needed systemctl restart polymarket-rsi-bot@rsi5-paper.service
fi

if [[ "$START_RSI15_PAPER" == "true" ]]; then
  sudo_if_needed systemctl restart polymarket-rsi-bot@rsi15-paper.service
fi

if [[ "$START_RSI5_LIVE" == "true" ]]; then
  sudo_if_needed systemctl restart polymarket-rsi-bot@rsi5-live.service
fi

if [[ "$START_DASHBOARD" == "true" ]] && [[ "$ENABLE_DASHBOARD" == "true" ]]; then
  sudo_if_needed systemctl restart polymarket-dashboard.service
fi

cat <<EOF
Lightsail service install complete.

Repo root: $ROOT
Service user: $SERVICE_USER:$SERVICE_GROUP

Enabled lanes:
  rsi5-paper: $ENABLE_RSI5_PAPER
  rsi15-paper: $ENABLE_RSI15_PAPER
  rsi5-live: $ENABLE_RSI5_LIVE
  dashboard: $ENABLE_DASHBOARD

Started lanes:
  rsi5-paper: $START_RSI5_PAPER
  rsi15-paper: $START_RSI15_PAPER
  rsi5-live: $START_RSI5_LIVE
  dashboard: $START_DASHBOARD

Useful commands:
  sudo systemctl status polymarket-rsi-bot@rsi5-paper.service
  sudo systemctl status polymarket-rsi-bot@rsi15-paper.service
  sudo systemctl status polymarket-dashboard.service
  sudo journalctl -u polymarket-rsi-bot@rsi5-paper.service -f
  sudo journalctl -u polymarket-rsi-bot@rsi15-paper.service -f
  sudo journalctl -u polymarket-dashboard.service -f
EOF
