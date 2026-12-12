# SPDX-License-Identifier: Apache-2.0

"""Small quaternion helpers and a complementary filter. No vendor fusion library."""

from __future__ import annotations

import math

import numpy as np


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1.0e-9:
        return np.zeros_like(vector)
    return vector / norm


def quat_normalize(quat: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(quat))
    if norm < 1.0e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return quat / norm


def quat_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = (float(v) for v in left)
    w2, x2, y2, z2 = (float(v) for v in right)
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def rotate(quat_wxyz: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Rotate ``vector`` by a body-to-world quaternion."""

    pure = np.array([0.0, float(vector[0]), float(vector[1]), float(vector[2])])
    conjugate = np.array([quat_wxyz[0], -quat_wxyz[1], -quat_wxyz[2], -quat_wxyz[3]])
    rotated = quat_multiply(quat_multiply(quat_wxyz, pure), conjugate)
    return rotated[1:]


def gravity_from_specific_force(accel_m_s2: np.ndarray) -> np.ndarray:
    """MEMS specific force points up at rest. Gravity in the sensor frame points down."""

    direction = normalize(np.asarray(accel_m_s2, dtype=float))
    if float(np.linalg.norm(direction)) < 0.5:
        return np.array([0.0, 0.0, -1.0])
    return -direction


def gravity_from_tilt(roll_rad: float, pitch_rad: float) -> np.ndarray:
    return np.array(
        [
            -math.sin(pitch_rad),
            math.sin(roll_rad) * math.cos(pitch_rad),
            -math.cos(roll_rad) * math.cos(pitch_rad),
        ]
    )


def tilt_angles(gravity: np.ndarray) -> tuple[float, float]:
    gx, gy, gz = (float(v) for v in gravity)
    pitch = math.asin(max(-1.0, min(1.0, -gx)))
    roll = math.atan2(gy, -gz)
    return roll, pitch


def quat_from_tilt(roll_rad: float, pitch_rad: float) -> np.ndarray:
    half_roll = 0.5 * roll_rad
    half_pitch = 0.5 * pitch_rad
    cr, sr = math.cos(half_roll), math.sin(half_roll)
    cp, sp = math.cos(half_pitch), math.sin(half_pitch)
    return quat_normalize(np.array([cr * cp, sr * cp, cr * sp, -sr * sp]))


def quat_angle(left: np.ndarray, right: np.ndarray) -> float:
    dot = abs(float(np.dot(quat_normalize(left), quat_normalize(right))))
    dot = min(1.0, max(0.0, dot))
    return 2.0 * math.acos(dot)


class ComplementaryFilter:
    """Gyro integration blended with accelerometer gravity. Used when SFLP is not fresh."""

    def __init__(self, gyro_weight: float = 0.98) -> None:
        self.gyro_weight = gyro_weight
        self.quaternion = np.array([1.0, 0.0, 0.0, 0.0])

    def update(self, gyro_rad_s: np.ndarray, accel_m_s2: np.ndarray, dt_s: float) -> np.ndarray:
        gravity = gravity_from_specific_force(accel_m_s2)
        accel_quat = _quat_from_gravity(gravity)
        omega = np.asarray(gyro_rad_s, dtype=float)
        increment = np.array([0.0, omega[0], omega[1], omega[2]]) * (0.5 * dt_s)
        integrated = quat_normalize(quat_multiply(self.quaternion, np.array([1.0, *increment[1:]])))
        blended = quat_normalize(
            self.gyro_weight * integrated + (1.0 - self.gyro_weight) * accel_quat
        )
        self.quaternion = blended
        return blended


def _quat_from_gravity(gravity: np.ndarray) -> np.ndarray:
    roll, pitch = tilt_angles(gravity)
    return quat_from_tilt(roll, pitch)
