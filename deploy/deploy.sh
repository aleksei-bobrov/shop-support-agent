#!/usr/bin/env bash
# Update the bot on the VPS: pull the code, install dependencies, rebuild the
# demo data, refresh the service file and restart the bot.
#
# Run from your admin account:
#
#     sudo bash /opt/shopbot/app/deploy/deploy.sh
#
# Note: rebuilding resets the demo orders, returns and tickets, which keeps the
# demo dates fresh ("delivered 5 days ago"). Daily message counts are kept.
set -euo pipefail

APP=/opt/shopbot/app
as_bot() { sudo -u shopbot -H "$@"; }

echo "==> Pulling the latest code"
as_bot git -C "$APP" pull --ff-only

echo "==> Installing dependencies"
as_bot "$APP/.venv/bin/pip" install --quiet -e "$APP"

echo "==> Stopping the bot while the data is rebuilt"
systemctl stop shop-bot 2>/dev/null || true
as_bot "$APP/.venv/bin/python" "$APP/scripts/setup.py"

echo "==> Installing the service file and starting the bot"
install -m 644 "$APP/deploy/shop-bot.service" /etc/systemd/system/shop-bot.service
systemctl daemon-reload
systemctl enable --now shop-bot
systemctl --no-pager --lines=5 status shop-bot
