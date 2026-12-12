# SPDX-License-Identifier: Apache-2.0

"""Locomotion rewards. Recovery terms are not in this revision.

Tracking terms are ``exp(-error^2 / sigma^2)``. Weights are the starting
values from the training plan. A flipped or fallen trunk is a termination,
not a recovery objective.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SIGMA_LIN = 0.25
SIGMA_YAW = 0.25
SIGMA_HEIGHT = 0.05
SIGMA_PITCH = 0.15
JOINT_LIMIT_MARGIN_RAD = 0.10

WEIGHTS = {
    "linear_velocity": 1.5,
    "yaw_rate": 1.0,
    "gait_schedule": 0.5,
    "air_time": 0.2,
    "pose": 0.5,
    "vertical_velocity": -1.0,
    "roll_pitch_rate": -0.05,
    "tilt": -2.0,
    "action_rate": -0.01,
    "joint_acc": -2.5e-7,
    "power": -2.0e-4,
    "torque_above_rated": -1.0,
    "slip": -0.25,
    "bad_contact": -1.0,
    "joint_limit": -5.0,
    "home_deviation": -0.5,
    "abduction": -0.1,
    "termination": -200.0,
}


@dataclass
class RewardInputs:
    lin_vel_xy: np.ndarray
    yaw_rate: float
    vel_cmd: np.ndarray
    height: float
    height_target: float
    pitch: float
    pitch_cmd: float
    projected_gravity: np.ndarray
    ang_vel: np.ndarray
    vz: float
    action: np.ndarray
    last_action: np.ndarray
    joint_acc: np.ndarray
    torque: np.ndarray
    joint_vel: np.ndarray
    rated: np.ndarray
    foot_contact: np.ndarray
    foot_speed: np.ndarray
    desired_stance: np.ndarray
    air_time: np.ndarray
    nonfoot_contact: bool
    self_collision: bool
    q: np.ndarray
    q_default: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    abduction_index: np.ndarray
    zero_command: bool
    terminated: bool


def _exp(error: np.ndarray, sigma: float) -> float:
    return float(np.exp(-np.sum(np.square(error)) / (sigma * sigma)))


def reward_terms(state: RewardInputs) -> dict[str, float]:
    height_score = math.exp(-((state.height - state.height_target) / SIGMA_HEIGHT) ** 2)
    pitch_score = math.exp(-((state.pitch - state.pitch_cmd) / SIGMA_PITCH) ** 2)
    gravity = np.asarray(state.projected_gravity, dtype=float)
    gravity = gravity / max(float(np.linalg.norm(gravity)), 1e-8)
    desired = np.array(
        [math.sin(state.pitch_cmd), 0.0, -math.cos(state.pitch_cmd)]
    )
    swing = ~np.asarray(state.desired_stance, dtype=bool)
    if np.any(swing):
        air = float(np.mean(np.clip(np.asarray(state.air_time)[swing], 0.0, 0.4)))
    else:
        air = 0.0
    dist = np.minimum(
        np.asarray(state.q) - np.asarray(state.lower),
        np.asarray(state.upper) - np.asarray(state.q),
    )
    excess = np.clip(np.abs(state.torque) - np.asarray(state.rated), 0.0, None)
    home = (
        float(np.sum(np.square(np.asarray(state.q) - np.asarray(state.q_default))))
        if state.zero_command
        else 0.0
    )
    return {
        "linear_velocity": _exp(np.asarray(state.lin_vel_xy) - np.asarray(state.vel_cmd[:2]), SIGMA_LIN),
        "yaw_rate": _exp(np.array([state.yaw_rate - state.vel_cmd[2]]), SIGMA_YAW),
        "gait_schedule": float(np.mean(np.asarray(state.foot_contact) == np.asarray(state.desired_stance))),
        "air_time": air,
        "pose": 0.5 * (height_score + pitch_score),
        "vertical_velocity": float(state.vz * state.vz),
        "roll_pitch_rate": float(state.ang_vel[0] ** 2 + state.ang_vel[1] ** 2),
        "tilt": float(1.0 - np.dot(gravity, desired)),
        "action_rate": float(np.sum(np.square(np.asarray(state.action) - np.asarray(state.last_action)))),
        "joint_acc": float(np.sum(np.square(state.joint_acc))),
        "power": float(np.sum(np.abs(np.asarray(state.torque) * np.asarray(state.joint_vel)))),
        "torque_above_rated": float(np.sum(excess)),
        "slip": float(np.sum(np.asarray(state.foot_speed) * np.asarray(state.foot_contact, dtype=float))),
        "bad_contact": 1.0 if state.nonfoot_contact or state.self_collision else 0.0,
        "joint_limit": float(np.sum(np.square(np.clip(JOINT_LIMIT_MARGIN_RAD - dist, 0.0, None)))),
        "home_deviation": home,
        "abduction": float(np.sum(np.square(np.asarray(state.q)[np.asarray(state.abduction_index)]))),
        "termination": 1.0 if state.terminated else 0.0,
    }


def total_reward(state: RewardInputs) -> tuple[float, dict[str, float]]:
    terms = reward_terms(state)
    return sum(WEIGHTS[name] * value for name, value in terms.items()), terms


def fallen(projected_gravity: np.ndarray, *, limit: float) -> bool:
    """Trunk tilt past ``limit`` radians. Upright gravity is ``[0, 0, -1]``."""

    gz = float(np.clip(-np.asarray(projected_gravity, dtype=float)[2], -1.0, 1.0))
    return abs(math.acos(gz)) > limit
