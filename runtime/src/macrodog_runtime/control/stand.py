# SPDX-License-Identifier: Apache-2.0

"""Scripted stand, sit, and the low-gain sign check used by calibration."""

from __future__ import annotations

import numpy as np

from macrodog_runtime.hal.types import JointCommand


class StandController:
    def __init__(self) -> None:
        self.q0 = np.zeros(0)
        self.target = np.zeros(0)
        self.t0 = 0.0
        self.started = False

    def start(self, measured: np.ndarray, target: np.ndarray, now_s: float) -> None:
        self.q0 = np.array(measured, dtype=float, copy=True)
        self.target = np.array(target, dtype=float, copy=True)
        self.t0 = now_s
        self.started = True

    def sample(self, now_s: float, duration_s: float) -> tuple[np.ndarray, float]:
        if not self.started:
            return self.target.copy(), 1.0
        if duration_s <= 0.0:
            blend = 1.0
        else:
            blend = min(1.0, max(0.0, (now_s - self.t0) / duration_s))
        smooth = blend * blend * (3.0 - 2.0 * blend)
        return (1.0 - smooth) * self.q0 + smooth * self.target, smooth

    def arrived(self, measured: np.ndarray, now_s: float, duration_s: float, tol_rad: float) -> bool:
        position, blend = self.sample(now_s, duration_s)
        del position
        if blend < 1.0:
            return False
        return float(np.max(np.abs(measured - self.target))) <= tol_rad


class Calibrator:
    """Jog each joint a few hundredths of a radian and require the matching sign."""

    def __init__(self, names: tuple[str, ...]) -> None:
        self.names = names
        self.origin = np.zeros(len(names))
        self.index = 0
        self.phase = 0
        self.failed = False
        self.done = False
        self.active = False

    def start(self, measured: np.ndarray) -> None:
        self.origin = np.array(measured, dtype=float, copy=True)
        self.index = 0
        self.phase = 0
        self.failed = False
        self.done = False
        self.active = True

    def sample(
        self,
        measured: np.ndarray,
        *,
        jog_rad: float,
        kp: float,
        kd: float,
        ticks: int,
    ) -> JointCommand:
        size = len(self.names)
        target = self.origin.copy()
        if not self.active or self.done:
            self.done = True
            return _command(target, kp, kd, enabled=False)
        if self.index >= size:
            self.done = True
            return _command(target, kp, kd, enabled=False)
        target[self.index] = self.origin[self.index] + jog_rad
        self.phase += 1
        if self.phase >= ticks:
            moved = float(measured[self.index] - self.origin[self.index])
            if moved <= jog_rad * 0.2:
                self.failed = True
                self.done = True
            self.phase = 0
            self.index += 1
            if self.index >= size:
                self.done = True
        return _command(target, kp, kd, enabled=not self.done)


def sit_pose(
    names: tuple[str, ...],
    default: tuple[float, ...],
    *,
    knee_extra: float,
    hip_pitch_extra: float,
    lower: tuple[float, ...],
    upper: tuple[float, ...],
) -> np.ndarray:
    pose = np.array(default, dtype=float, copy=True)
    for index, name in enumerate(names):
        if name.endswith("_knee"):
            pose[index] += knee_extra
        elif name.endswith("_hip_pitch"):
            pose[index] += hip_pitch_extra
        pose[index] = min(upper[index], max(lower[index], pose[index]))
    return pose


def _command(position: np.ndarray, kp: float, kd: float, *, enabled: bool) -> JointCommand:
    size = int(position.shape[0])
    return JointCommand(
        position,
        np.zeros(size),
        np.full(size, kp),
        np.full(size, kd),
        np.zeros(size),
        enabled,
    )
