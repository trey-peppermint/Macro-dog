# SPDX-License-Identifier: Apache-2.0

"""Joint-space samples shared by the hardware, mock, and sim backends."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class JointState:
    position: np.ndarray
    velocity: np.ndarray
    torque: np.ndarray
    temperature_c: np.ndarray
    current_a: np.ndarray
    ages_s: np.ndarray

    @property
    def size(self) -> int:
        return int(self.position.shape[0])


@dataclass
class JointCommand:
    position: np.ndarray
    velocity: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    torque_ff: np.ndarray
    enabled: bool

    def copy(self) -> JointCommand:
        return JointCommand(
            self.position.copy(),
            self.velocity.copy(),
            self.kp.copy(),
            self.kd.copy(),
            self.torque_ff.copy(),
            self.enabled,
        )


@dataclass(frozen=True)
class ActuatorCommand:
    position_rad: float
    velocity_rad_s: float
    kp: float
    kd: float
    torque_nm: float
    enable: bool


@dataclass(frozen=True)
class ActuatorState:
    position_rad: float
    velocity_rad_s: float
    torque_nm: float
    temperature_c: float
    fault_flags: int
    timestamp_s: float


@dataclass(frozen=True)
class ImuSample:
    quaternion_wxyz: np.ndarray
    angular_velocity: np.ndarray
    projected_gravity: np.ndarray
    timestamp_s: float
    healthy: bool
    crosscheck_rad: float | None


@dataclass(frozen=True)
class PowerSample:
    pack_voltage_v: float
    pack_current_a: float
    timestamp_s: float
    healthy: bool
    topology: str
    # True when the latched e-stop has opened the motor bus. Logic power stays up.
    estop_latched: bool = False


def zeros_command(size: int, *, enabled: bool = False) -> JointCommand:
    zero = np.zeros(size, dtype=float)
    return JointCommand(
        zero.copy(),
        zero.copy(),
        zero.copy(),
        zero.copy(),
        zero.copy(),
        enabled,
    )


def hold_command(
    position: np.ndarray,
    *,
    kp: float,
    kd: float,
    enabled: bool,
) -> JointCommand:
    size = int(position.shape[0])
    return JointCommand(
        np.array(position, dtype=float, copy=True),
        np.zeros(size, dtype=float),
        np.full(size, kp, dtype=float),
        np.full(size, kd, dtype=float),
        np.zeros(size, dtype=float),
        enabled,
    )
