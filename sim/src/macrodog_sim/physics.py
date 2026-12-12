# SPDX-License-Identifier: Apache-2.0

"""Impedance law and the datasheet torque-speed clip.

``tau = kp * (q_target - q) - kd * qvel``, then clipped to the linear
torque-speed curve. Peak torque is the hard clamp. Rated torque is a reward
threshold, not this clamp. Knee peak and no-load speed already include the
1.5 ratio; this function does not apply it again. Position targets are
radians at the joint.
"""

from __future__ import annotations

import numpy as np


def dc_motor_clip(
    effort: np.ndarray,
    velocity: np.ndarray,
    saturation: np.ndarray,
    velocity_limit: np.ndarray,
    force_limit: np.ndarray,
) -> np.ndarray:
    """Match mjlab's ``dc_motor_clip`` with ``force_limit == saturation == peak``."""

    vel_at_effort_lim = velocity_limit * (1.0 + force_limit / saturation)
    vel_clipped = np.clip(velocity, -vel_at_effort_lim, vel_at_effort_lim)
    top = saturation * (1.0 - vel_clipped / velocity_limit)
    bottom = saturation * (-1.0 - vel_clipped / velocity_limit)
    max_effort = np.minimum(top, force_limit)
    min_effort = np.maximum(bottom, -force_limit)
    return np.clip(effort, min_effort, max_effort)


def impedance_torque(
    q: np.ndarray,
    qd: np.ndarray,
    target: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
    peak: np.ndarray,
    speed: np.ndarray,
) -> np.ndarray:
    raw = kp * (target - q) - kd * qd
    return dc_motor_clip(raw, qd, peak, speed, peak)


class DelayBuffer:
    """Hold a position target for a whole number of physics steps.

    A lag of 0 returns the new target on the same step.
    """

    def __init__(self, width: int, lag_steps: int):
        self.lag = max(0, int(lag_steps))
        self._slots = [np.zeros(width) for _ in range(self.lag)]

    def reset(self, value: np.ndarray) -> None:
        held = np.array(value, dtype=float, copy=True)
        for slot in self._slots:
            slot[:] = held

    def push(self, value: np.ndarray) -> np.ndarray:
        held = np.array(value, dtype=float, copy=True)
        if self.lag == 0:
            return held
        self._slots.append(held)
        return self._slots.pop(0)
