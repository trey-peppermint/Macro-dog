# SPDX-License-Identifier: Apache-2.0

"""Build observations and decode actions through the shared contract hooks.

The knee ratio is not applied in this module.
"""

from __future__ import annotations

import math

import numpy as np
from macrodog_contract import (
    GAIT_NAMES,
    ActionLayout,
    ContractError,
    ObservationLayout,
    RobotParams,
    assemble_observation,
    joint_position_targets,
)

from macrodog_runtime.config import SafetyConfig
from macrodog_runtime.hal.types import JointCommand


class GaitClock:
    def __init__(self, safety: SafetyConfig) -> None:
        self.hz = dict(safety.gait_hz)
        self.phase = 0.0
        self.gait = "trot"

    def advance(self, dt_s: float, gait: str) -> tuple[float, float]:
        if gait not in GAIT_NAMES:
            gait = "trot"
        self.gait = gait
        if gait == "stand":
            self.phase = 0.0
            return (0.0, 0.0)
        rate = self.hz.get(gait, 0.0)
        self.phase = (self.phase + rate * dt_s) % 1.0
        angle = 2.0 * math.pi * self.phase
        return (math.sin(angle), math.cos(angle))

    def one_hot(self, gait: str) -> tuple[float, float, float, float]:
        values = [0.0, 0.0, 0.0, 0.0]
        if gait in GAIT_NAMES:
            values[GAIT_NAMES.index(gait)] = 1.0
        else:
            values[GAIT_NAMES.index("trot")] = 1.0
        return (values[0], values[1], values[2], values[3])


def observation_terms(
    *,
    angular_velocity: np.ndarray,
    projected_gravity: np.ndarray,
    velocity_cmd: tuple[float, float, float],
    pose_cmd: tuple[float, float],
    gait_cmd: tuple[float, float, float, float],
    gait_clock: tuple[float, float],
    joint_position: np.ndarray,
    joint_velocity: np.ndarray,
    last_action: np.ndarray,
    default_position: tuple[float, ...],
    head_position: np.ndarray | None = None,
    head_velocity: np.ndarray | None = None,
    head_target: np.ndarray | None = None,
    head_default: tuple[float, ...] = (),
) -> dict[str, tuple[float, ...]]:
    joint_delta = tuple(
        float(joint_position[index]) - default_position[index]
        for index in range(len(default_position))
    )
    terms = {
        "base_ang_vel": _three(angular_velocity),
        "projected_gravity": _three(projected_gravity),
        "velocity_cmd": velocity_cmd,
        "pose_cmd": pose_cmd,
        "gait_cmd": gait_cmd,
        "gait_clock": gait_clock,
        "joint_pos": joint_delta,
        "joint_vel": tuple(float(value) for value in joint_velocity),
        "last_action": tuple(float(value) for value in last_action),
    }
    if head_position is not None and head_default:
        velocity = () if head_velocity is None else head_velocity
        target = head_default if head_target is None else head_target
        terms["head_joint_pos"] = tuple(
            float(head_position[index]) - head_default[index]
            for index in range(len(head_default))
        )
        terms["head_joint_vel"] = tuple(float(value) for value in velocity)
        terms["head_joint_target"] = tuple(
            float(target[index]) - head_default[index]
            for index in range(len(head_default))
        )
    return terms


def build_observation(
    terms: dict[str, tuple[float, ...]],
    layout: ObservationLayout,
) -> tuple[float, ...]:
    return assemble_observation(terms, layout)


def decode_action(
    action: np.ndarray,
    robot: RobotParams,
    layout: ActionLayout,
    *,
    lower_rad: tuple[float, ...],
    upper_rad: tuple[float, ...],
    clip: float,
) -> tuple[float, ...]:
    """Joint position targets. ``layout.scale_rad`` is the only scale applied."""

    return joint_position_targets(
        [float(value) for value in action],
        default_rad=robot.default_position_rad,
        lower_rad=lower_rad,
        upper_rad=upper_rad,
        scale_rad=layout.scale_rad,
        clip=clip,
    )


def action_is_sane(action: np.ndarray, sanity_abs: float, size: int) -> bool:
    if action.shape != (size,):
        return False
    if not np.all(np.isfinite(action)):
        return False
    return bool(np.max(np.abs(action)) <= sanity_abs)


def targets_to_command(
    targets: tuple[float, ...],
    *,
    kp: float,
    kd: float,
) -> JointCommand:
    position = np.array(targets, dtype=float)
    size = position.shape[0]
    return JointCommand(
        position,
        np.zeros(size),
        np.full(size, kp),
        np.full(size, kd),
        np.zeros(size),
        True,
    )


def clip_velocity_command(
    vx: float,
    vy: float,
    yaw: float,
    *,
    zero: bool,
) -> tuple[float, float, float]:
    if zero:
        return (0.0, 0.0, 0.0)
    return (
        min(1.5, max(-1.0, vx)),
        min(0.5, max(-0.5, vy)),
        min(1.5, max(-1.5, yaw)),
    )


def clip_pose_command(height: float, pitch: float) -> tuple[float, float]:
    return (min(0.1, max(-0.1, height)), min(0.4, max(-0.4, pitch)))


def _three(values: np.ndarray) -> tuple[float, float, float]:
    return (float(values[0]), float(values[1]), float(values[2]))


def decode_or_raise(
    action: np.ndarray,
    robot: RobotParams,
    layout: ActionLayout,
    *,
    lower_rad: tuple[float, ...],
    upper_rad: tuple[float, ...],
    clip: float,
) -> tuple[float, ...]:
    try:
        return decode_action(
            action,
            robot,
            layout,
            lower_rad=lower_rad,
            upper_rad=upper_rad,
            clip=clip,
        )
    except ContractError as exc:
        raise ContractError(str(exc)) from exc
