# SPDX-License-Identifier: Apache-2.0
"""Joint frames for the loaded robot. No geometry kernel."""

from __future__ import annotations

import math

from macrodog_contract.params import RobotParams

# Positive knee flexion is a right-hand rotation about -y in the thigh frame.
# The parameter file records the knee axis line as +y (the same line as hip
# pitch). The frames lock says positive knee motion is flexion_backward, and
# the standing note puts the foot under the hip when hip pitch is half the
# knee angle. Those two statements agree if the revolute joint's right-hand
# axis is -y. Hip pitch stays +y: positive pitch carries the thigh rearward.
KNEE_RIGHT_HAND_AXIS = (0.0, -1.0, 0.0)


def foot_from_hip(pitch_rad: float, knee_rad: float, thigh_m: float, shank_m: float):
    """Foot-centre position relative to the hip-pitch origin, abduction zero.

    Returns metres in the hip-pitch frame (x forward, y left, z up).
    """

    sine = math.sin(pitch_rad)
    cosine = math.cos(pitch_rad)
    knee_x = -thigh_m * sine
    knee_z = -thigh_m * cosine
    # Right-hand about -y by ``knee_rad`` is R_y(-knee_rad).
    shank_x = shank_m * math.sin(knee_rad)
    shank_z = -shank_m * math.cos(knee_rad)
    foot_x = knee_x + shank_x * cosine + shank_z * sine
    foot_z = knee_z - shank_x * sine + shank_z * cosine
    return (foot_x, 0.0, foot_z)


def leg_stations(robot: RobotParams):
    """Hip-station positions in the ``hip_front`` frame, metres.

    The root is the front hip module. Rear stations sit one hip spacing
    behind it. The abduction axis is inboard of the leg plane by the
    abduction offset, which is what makes the track width.
    """

    spacing = robot.hip_spacing_m
    abd_y = robot.abduction_axis_y_m
    offset = robot.abduction_offset_m
    stations = {}
    for leg in robot.leg_order:
        side = 1.0 if leg.endswith("l") else -1.0
        fore = leg.startswith("f")
        origin_x = 0.0 if fore else -spacing
        stations[leg] = {
            "side": side,
            "spine_dir": -1.0 if fore else 1.0,
            "abduction_xyz": (origin_x, side * abd_y, 0.0),
            "hip_pitch_in_hip": (0.0, side * offset, 0.0),
            "knee_in_thigh": (0.0, 0.0, -robot.thigh_m),
            "foot_in_shank": (0.0, 0.0, -robot.shank_m),
        }
    return stations
