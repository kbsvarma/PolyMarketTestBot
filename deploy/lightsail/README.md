# Lightsail Deployment

This repo now includes Linux service assets for the three BTC RSI lanes:

- `rsi5-paper`
- `rsi15-paper`
- `rsi5-live`

## Instance Settings

The current target cloud box is intentionally simple and cheap:

- Provider: AWS Lightsail
- Region: Europe (Ireland) / `eu-west-1`
- Blueprint: Ubuntu `24.04 LTS`
- Bundle: `$12/month`
- Bundle resources:
  - `2 GB` memory
  - `2 vCPU`
  - `60 GB` SSD
  - `3 TB` transfer

These settings are documented here so the deployment thread and the local-ops
thread stay aligned on the same target machine profile.

The intended Ubuntu 24.04 flow is:

1. SSH to the Lightsail instance.
2. Install git and clone the repo.
3. Copy the required env files into the repo root:
   - `.env`
   - `.env.polymarket_rsi5.paper`
   - `.env.polymarket_rsi15`
   - `.env.polymarket_rsi5` only when live is ready to be enabled
4. Run `scripts/install_lightsail_services.sh`.
5. Start only the paper services first.
6. Verify `systemd`, log files, and the local-only dashboard.
7. Enable the live service later after an explicit go decision.

## Secure Inputs

This deployment setup assumes the following files are provided directly on the
server and are **not** committed to git:

- `.env`
- `.env.polymarket_rsi5.paper`
- `.env.polymarket_rsi15`
- `.env.polymarket_rsi5`

The repo only contains the service wiring and operational scripts. Secrets stay
out of version control.

## Server Bootstrap

Clone the repo somewhere under the service user's home directory. Example:

```bash
sudo apt-get update
sudo apt-get install -y git
git clone <repo-url> ~/PolyMarketTestBot
cd ~/PolyMarketTestBot
```

Install the Python runtime, venv, requirements, and service units:

```bash
./scripts/install_lightsail_services.sh
```

If you already copied the env files and want to immediately start paper:

```bash
START_PAPER=true ./scripts/install_lightsail_services.sh
```

## Start And Stop

Start paper and dashboard:

```bash
sudo systemctl start polymarket-rsi-bot@rsi5-paper.service
sudo systemctl start polymarket-rsi-bot@rsi15-paper.service
sudo systemctl start polymarket-dashboard.service
```

Enable paper and dashboard at boot:

```bash
sudo systemctl enable polymarket-rsi-bot@rsi5-paper.service
sudo systemctl enable polymarket-rsi-bot@rsi15-paper.service
sudo systemctl enable polymarket-dashboard.service
```

Enable live later:

```bash
sudo systemctl enable --now polymarket-rsi-bot@rsi5-live.service
```

Stop a lane:

```bash
sudo systemctl stop polymarket-rsi-bot@rsi5-paper.service
```

Disable live again:

```bash
sudo systemctl disable --now polymarket-rsi-bot@rsi5-live.service
```

## Verification

Service state:

```bash
sudo systemctl status polymarket-rsi-bot@rsi5-paper.service
sudo systemctl status polymarket-rsi-bot@rsi15-paper.service
sudo systemctl status polymarket-dashboard.service
```

`systemd` logs:

```bash
sudo journalctl -u polymarket-rsi-bot@rsi5-paper.service -f
sudo journalctl -u polymarket-rsi-bot@rsi15-paper.service -f
sudo journalctl -u polymarket-dashboard.service -f
```

Bot-written logs and status files:

- `logs/polymarket_rsi5_bot_paper/`
- `logs/polymarket_rsi15_bot/`
- `data/polymarket_rsi5_bot_paper/status.json`
- `data/polymarket_rsi15_bot/status.json`

Dashboard health check from the VM:

```bash
curl -fsS http://127.0.0.1:8501/_stcore/health
```

Open the dashboard from your local machine with an SSH tunnel:

```bash
ssh -L 8501:127.0.0.1:8501 <user>@<lightsail-host>
```

Then browse to:

```text
http://127.0.0.1:8501
```

## Notes

- The dashboard intentionally binds to `127.0.0.1` by default so it is not internet-facing.
- `systemd` handles restart behavior; the Python bots continue writing their structured CSV, JSONL, and `status.json` artifacts under `logs/` and `data/`.
- The live service is installed with the same runner pattern but is left disabled until explicitly enabled.
- Local development currently uses detached `screen` supervision. The Lightsail
  path is different on purpose: cloud should use `systemd`, while local can stay
  lightweight and interactive.
