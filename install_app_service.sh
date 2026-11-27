#!/bin/bash
# Install the fruit-cascade web UI as a systemd service that starts at boot,
# waits for the network, and retries the camera until it appears.
#
# Run on the Pi, from ~/exp:
#     sudo bash install_app_service.sh
#
# Uninstall:
#     sudo systemctl disable --now fruitapp fruit-prep
#     sudo rm /etc/systemd/system/fruitapp.service /etc/systemd/system/fruit-prep.service
set -e

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_USER="${SUDO_USER:-fruitpi7}"
HOME_DIR="$(getent passwd "$APP_USER" | cut -d: -f6)"
PY="$HOME_DIR/.venv/bin/python"

MODEL_DIR="models"
[ -d "$APP_DIR/models" ] || MODEL_DIR="."

if [ ! -x "$PY" ]; then
  echo "venv python not found at $PY" >&2
  exit 1
fi

echo "app dir : $APP_DIR"
echo "user    : $APP_USER"
echo "python  : $PY"

# --- root prep: bluetooth off, wifi power save off -------------------------
cat >/etc/systemd/system/fruit-prep.service <<EOF
[Unit]
Description=Fruit demo prep (bluetooth off, wifi power save off)
After=network.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/bin/sh -c 'rfkill block bluetooth || true; iwconfig wlan0 power off || true'

[Install]
WantedBy=multi-user.target
EOF

# --- the app ---------------------------------------------------------------
cat >/etc/systemd/system/fruitapp.service <<EOF
[Unit]
Description=Fruit cascade web UI
Wants=network-online.target
After=network-online.target NetworkManager-wait-online.service fruit-prep.service
StartLimitIntervalSec=0

[Service]
Type=simple
User=$APP_USER
WorkingDirectory=$APP_DIR
Environment=PYTHONUNBUFFERED=1
# wait up to 2 minutes for the camera to enumerate, then start anyway
ExecStartPre=/bin/sh -c 'for i in \$(seq 1 24); do [ -e /dev/video0 ] && break; sleep 5; done; true'
ExecStart=$PY $APP_DIR/app.py \\
  --gate $MODEL_DIR/gate_ssm_ptq.tflite \\
  --expert $MODEL_DIR/expert_ssm_ptq.tflite \\
  --labels $MODEL_DIR/gate_ssm_ptq_labels.json \\
  --th 0.90 --width 320 --height 240 --fps 30 --port 8000
Restart=always
RestartSec=10
StandardOutput=append:$APP_DIR/app.log
StandardError=append:$APP_DIR/app.log

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now fruit-prep.service
systemctl enable --now fruitapp.service

sleep 5
systemctl --no-pager --lines=15 status fruitapp.service || true

IP="$(hostname -I | awk '{print $1}')"
echo
echo "service installed. open http://$IP:8000 from your phone."
echo "logs:    tail -f $APP_DIR/app.log"
echo "restart: sudo systemctl restart fruitapp"
echo "stop:    sudo systemctl stop fruitapp"
