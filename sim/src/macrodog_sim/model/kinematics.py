# SPDX-License-Identifier: Apache-2.0

"""Standing geometry for the backward knee.

Positive hip pitch is a right-hand rotation about +y, so the thigh swings
rearward. Positive knee flexion is a right-hand rotation about -y. With that
sign the default angles in ``params/robot.toml`` put the foot under the hip.
The anatomical knee axis is still the lateral y axis; the hinge sign is what
makes positive q fold the leg backward.
"""

from __future__ import annotations

import math

import numpy as np

from macrodog_contract import RobotParams


def ry(angle: float) -> np.ndarray:
    c = math.cos(angle)
    s = math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def foot_from_hip(hip: float, knee: float, thigh: float, shank: float) -> np.ndarray:
    """Foot-centre offset from the hip-pitch axis, in the hip frame."""

    thigh_dir = ry(hip) @ np.array([0.0, 0.0, -1.0])
    shank_dir = ry(hip) @ ry(-knee) @ np.array([0.0, 0.0, -1.0])
    return thigh * thigh_dir + shank * shank_dir


def stand_height(robot: RobotParams) -> float:
    """Hip-module origin height when the foot sphere rests on z = 0."""

    foot = foot_from_hip(
        robot.joint_spec("hip_pitch").default_rad,
        robot.joint_spec("knee").default_rad,
        robot.thigh_m,
        robot.shank_m,
    )
    return float(-foot[2] + robot.foot_diameter_m / 2.0)


def knee_mujoco_axis() -> tuple[float, float, float]:
    """Hinge axis whose positive rotation is backward flexion."""

    return (0.0, -1.0, 0.0)
