# SPDX-License-Identifier: Apache-2.0

"""Domain-randomization ranges shared by the CPU env and the mjlab task."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from macrodog_contract import RobotParams

from macrodog_sim.config import (
    ACTION_DELAY_S,
    ARMATURE_SCALE,
    ENCODER_BIAS_RAD,
    FOOT_FRICTION_RANGE,
    GRAVITY_NOISE,
    GYRO_BIAS_RAD_S,
    GYRO_NOISE_RAD_S,
    INIT_BASE_VEL_M_S,
    INIT_JOINT_RAD,
    JOINT_FRICTION_DAMPING_SCALE,
    JOINT_POS_NOISE_RAD,
    JOINT_VEL_NOISE_RAD_S,
    KP_KD_SCALE,
    LINK_MASS_SCALE,
    MOTOR_STRENGTH_SCALE,
    OBS_DELAY_S,
    PAYLOAD_FRACTION,
    PHYSICS_TIMESTEP_S,
    PUSH_ANG_RAD_S,
    PUSH_INTERVAL_S,
    PUSH_LIN_M_S,
    PUSH_LIN_ROUGH_M_S,
    TRUNK_COM_FRACTION_OF_LENGTH,
    TRUNK_MASS_SCALE,
)


def mass_scale_to_alpha(scale: tuple[float, float]) -> tuple[float, float]:
    """``pseudo_inertia`` scales mass by ``e^{2α}``."""

    return tuple(0.5 * math.log(value) for value in scale)  # type: ignore[return-value]


@dataclass(frozen=True)
class RandomizationRanges:
    trunk_mass_scale: tuple[float, float]
    link_mass_scale: tuple[float, float]
    trunk_mass_alpha: tuple[float, float]
    link_mass_alpha: tuple[float, float]
    payload_kg: tuple[float, float]
    trunk_com_m: tuple[float, float]
    foot_friction: tuple[float, float]
    motor_strength: tuple[float, float]
    kp_kd_scale: tuple[float, float]
    joint_friction_damping_scale: tuple[float, float]
    armature_scale: tuple[float, float]
    voltage_v: tuple[float, float]
    action_delay_s: tuple[float, float]
    obs_delay_s: tuple[float, float]
    encoder_bias_rad: tuple[float, float]
    gyro_noise: float
    gyro_bias: float
    gravity_noise: float
    joint_pos_noise: float
    joint_vel_noise: float
    push_lin: float
    push_ang: float
    push_interval_s: tuple[float, float]
    init_joint_rad: float
    init_base_vel: float

    def sample(self, rng: np.random.Generator, n_joints: int) -> dict[str, np.ndarray | float]:
        return {
            "trunk_mass_scale": float(rng.uniform(*self.trunk_mass_scale)),
            "link_mass_scale": float(rng.uniform(*self.link_mass_scale)),
            "payload_kg": float(rng.uniform(*self.payload_kg)),
            "trunk_com_m": rng.uniform(*self.trunk_com_m, size=3),
            "foot_friction": float(rng.uniform(*self.foot_friction)),
            "motor_strength": float(rng.uniform(*self.motor_strength)),
            "kp_kd_scale": float(rng.uniform(*self.kp_kd_scale)),
            "joint_friction_damping_scale": float(rng.uniform(*self.joint_friction_damping_scale)),
            "armature_scale": float(rng.uniform(*self.armature_scale)),
            "action_delay_steps": int(
                round(float(rng.uniform(*self.action_delay_s)) / PHYSICS_TIMESTEP_S)
            ),
            "encoder_bias": rng.uniform(*self.encoder_bias_rad, size=n_joints),
            "gyro_bias": rng.uniform(-self.gyro_bias, self.gyro_bias, size=3),
        }


def ranges_for(robot: RobotParams, *, rough: bool = False) -> RandomizationRanges:
    com = TRUNK_COM_FRACTION_OF_LENGTH * robot.hip_spacing_m
    return RandomizationRanges(
        trunk_mass_scale=TRUNK_MASS_SCALE,
        link_mass_scale=LINK_MASS_SCALE,
        trunk_mass_alpha=mass_scale_to_alpha(TRUNK_MASS_SCALE),
        link_mass_alpha=mass_scale_to_alpha(LINK_MASS_SCALE),
        payload_kg=(0.0, PAYLOAD_FRACTION[1] * robot.mass_nominal_kg),
        trunk_com_m=(-com, com),
        foot_friction=FOOT_FRICTION_RANGE,
        motor_strength=MOTOR_STRENGTH_SCALE,
        kp_kd_scale=KP_KD_SCALE,
        joint_friction_damping_scale=JOINT_FRICTION_DAMPING_SCALE,
        armature_scale=ARMATURE_SCALE,
        voltage_v=(robot.battery.min_v, robot.battery.max_v),
        action_delay_s=ACTION_DELAY_S,
        obs_delay_s=OBS_DELAY_S,
        encoder_bias_rad=ENCODER_BIAS_RAD,
        gyro_noise=GYRO_NOISE_RAD_S,
        gyro_bias=GYRO_BIAS_RAD_S,
        gravity_noise=GRAVITY_NOISE,
        joint_pos_noise=JOINT_POS_NOISE_RAD,
        joint_vel_noise=JOINT_VEL_NOISE_RAD_S,
        push_lin=PUSH_LIN_ROUGH_M_S if rough else PUSH_LIN_M_S,
        push_ang=PUSH_ANG_RAD_S,
        push_interval_s=PUSH_INTERVAL_S,
        init_joint_rad=INIT_JOINT_RAD,
        init_base_vel=INIT_BASE_VEL_M_S,
    )


def sample_draw(robot: RobotParams, rng: np.random.Generator, *, rough: bool = False) -> dict:
    spec = ranges_for(robot, rough=rough)
    n_joints = len(robot.joint_names)
    draw = spec.sample(rng, n_joints)
    draw["voltage_scale"] = float(rng.uniform(*spec.voltage_v) / robot.battery.nominal_v)
    draw["gyro_noise"] = spec.gyro_noise
    draw["gravity_noise"] = spec.gravity_noise
    draw["joint_pos_noise"] = spec.joint_pos_noise
    draw["joint_vel_noise"] = spec.joint_vel_noise
    return draw


def in_range(value: float, bounds: tuple[float, float], *, tol: float = 1e-9) -> bool:
    return bounds[0] - tol <= value <= bounds[1] + tol
