#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Bring up the Jetson Orin Nano Super SocketCAN ports.
# The bitrate is the value load_robot() publishes. These cables carry no motor power.

set -eu
BITRATE=${MACRODOG_CAN_BITRATE:-1000000}
for IFACE in can0 can1; do
    ip link set "$IFACE" down 2>/dev/null || true
    ip link set "$IFACE" type can bitrate "$BITRATE"
    ip link set "$IFACE" up
done
