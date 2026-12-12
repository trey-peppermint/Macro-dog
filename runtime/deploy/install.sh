#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Install the control service on a Jetson Orin Nano Super.
# Motor power stays on the central PDB. This script does not energise actuators.

set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd)
PREFIX=${PREFIX:-/opt/macrodog}

if ! id macrodog >/dev/null 2>&1; then
    useradd --system --create-home --shell /usr/sbin/nologin macrodog
fi
usermod -a -G dialout,i2c,gpio,video macrodog || true
install -d -o macrodog -g macrodog "$PREFIX"
if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required to install the locked environment" >&2
    exit 1
fi
export UV_PROJECT_ENVIRONMENT="$PREFIX/.venv"
uv sync --project "$ROOT" --package macrodog-runtime --frozen
chown -R macrodog:macrodog "$PREFIX"
BITRATE=$(cd "$ROOT" && "$PREFIX/.venv/bin/python" -c 'from macrodog_contract import load_robot; print(load_robot().can_bitrate)')
install -m 0755 "$ROOT/runtime/deploy/network/can-setup.sh" /usr/local/sbin/macrodog-can-setup
install -m 0644 "$ROOT/runtime/deploy/systemd/macrodog-can.service" /etc/systemd/system/
install -m 0644 "$ROOT/runtime/deploy/systemd/macrodog-control.service" /etc/systemd/system/
install -m 0644 "$ROOT/runtime/deploy/udev/99-macrodog.rules" /etc/udev/rules.d/99-macrodog.rules
udevadm control --reload-rules || true
install -d /etc/systemd/system/macrodog-control.service.d
printf '[Service]\nWorkingDirectory=%s\n' "$ROOT" > /etc/systemd/system/macrodog-control.service.d/workdir.conf
printf 'MACRODOG_CAN_BITRATE=%s\n' "$BITRATE" > /etc/macrodog-can.env
systemctl daemon-reload
echo "Installed. Enable macrodog-can and macrodog-control only after bus-scan and doctor pass."
