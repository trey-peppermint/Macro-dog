# SPDX-License-Identifier: Apache-2.0

"""Read actuator ids. Scanning does not enable torque."""

from __future__ import annotations

from macrodog_runtime.app import ControlApp


def scan(app: ControlApp) -> dict[str, list[int]]:
    return app._scan()
