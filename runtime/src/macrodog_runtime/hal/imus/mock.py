# SPDX-License-Identifier: Apache-2.0

"""Synthetic IMU and a single pack monitor for the central PDB."""

from __future__ import annotations

import numpy as np

from macrodog_runtime.hal.imus.fusion import gravity_from_tilt, quat_from_tilt
from macrodog_runtime.hal.types import ImuSample, PowerSample


class MockImu:
    def __init__(self) -> None:
        self.roll = 0.0
        self.pitch = 0.0
        self.gyro = np.zeros(3)
        self.stale_s = 0.0
        self.healthy = True
        self.crosscheck_rad: float | None = 0.0

    def read(self, now_s: float) -> ImuSample:
        gravity = gravity_from_tilt(self.roll, self.pitch)
        quat = quat_from_tilt(self.roll, self.pitch)
        return ImuSample(
            quat,
            np.array(self.gyro, dtype=float, copy=True),
            gravity,
            now_s - self.stale_s,
            self.healthy,
            self.crosscheck_rad,
        )


class MockPower:
    """One pack reading. There is no per-actuator power chain."""

    def __init__(self, nominal_v: float) -> None:
        self.voltage = nominal_v
        self.current = 1.5
        self.stale_s = 0.0
        self.healthy = True
        self.topology = "central_star"
        self.estop_latched = False

    def read(self, now_s: float) -> PowerSample:
        return PowerSample(
            pack_voltage_v=self.voltage,
            pack_current_a=self.current,
            timestamp_s=now_s - self.stale_s,
            healthy=self.healthy,
            topology=self.topology,
            estop_latched=self.estop_latched,
        )
