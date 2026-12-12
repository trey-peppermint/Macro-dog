# SPDX-License-Identifier: Apache-2.0

"""Sensor cutoffs and the last-stage command filter.

The filter is a pure function. It never reads a device. Every command it
returns is finite. Impedance targets stay inside the soft limits derived
from params/robot.toml.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from macrodog_contract import RobotParams

from macrodog_runtime.config import SafetyConfig
from macrodog_runtime.control.state_machine import Event, State
from macrodog_runtime.hal.imus.fusion import tilt_angles
from macrodog_runtime.hal.types import (
    ImuSample,
    JointCommand,
    JointState,
    PowerSample,
    zeros_command,
)


@dataclass
class SafetyMemory:
    overcurrent_s: float = 0.0
    late_ticks: int = 0
    fault_ticks: int = 0
    still_s: float = 0.0
    sit_latched: bool = False
    last_position: np.ndarray | None = None
    reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Assessment:
    events: tuple[Event, ...]
    derate: float
    zero_velocity: bool
    sit_down: bool
    reasons: tuple[str, ...]
    still: bool


def soft_limits(
    robot: RobotParams,
    margin_rad: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    lower = tuple(low + margin_rad for low in robot.lower_rad)
    upper = tuple(high - margin_rad for high in robot.upper_rad)
    for index, (low, high, default) in enumerate(
        zip(lower, upper, robot.default_position_rad, strict=True)
    ):
        if low >= high or not low <= default <= high:
            raise ValueError(f"soft limits exclude the default pose of joint {index}")
    return lower, upper


def joint_speed_limits(robot: RobotParams, factor: float) -> tuple[float, ...]:
    limits: list[float] = []
    for name in robot.joint_names:
        suffix = name.split("_", 1)[1]
        limits.append(robot.joint_spec(suffix).no_load_rad_s * factor)
    return tuple(limits)


def joint_torque_caps(robot: RobotParams) -> np.ndarray:
    caps = []
    for name in robot.joint_names:
        suffix = name.split("_", 1)[1]
        caps.append(robot.joint_spec(suffix).peak_nm)
    return np.array(caps, dtype=float)


def assess(
    *,
    state: State,
    joint: JointState,
    imu: ImuSample,
    power: PowerSample,
    operator_age_s: float,
    lateness_s: float,
    watchdog_tripped: bool,
    now_s: float,
    period_s: float,
    safety: SafetyConfig,
    robot: RobotParams,
    memory: SafetyMemory,
    soft_lower: tuple[float, ...],
    soft_upper: tuple[float, ...],
) -> Assessment:
    reasons: list[str] = []
    events: list[Event] = []
    derate = 1.0
    zero_velocity = False
    sit_down = False

    imu_age = max(0.0, now_s - imu.timestamp_s)

    if (not imu.healthy) or imu_age > safety.imu_timeout_ticks * period_s:
        reasons.append("imu_comms")
        events.append(Event.FAULT)
    if (not power.healthy) or power.topology != "central_star":
        reasons.append("power_comms")
        events.append(Event.FAULT)
    elif power.pack_voltage_v <= robot.battery.trip_v:
        reasons.append("undervoltage")
        events.append(Event.FAULT)
    elif power.pack_voltage_v <= robot.battery.warn_v:
        reasons.append("undervoltage_warn")
        sit_down = True
    if power.pack_current_a > safety.pack_trip_a:
        reasons.append("pack_overcurrent")
        events.append(Event.FAULT)

    actuator_limit = safety.actuator_timeout_ticks * period_s
    if float(np.max(joint.ages_s)) > actuator_limit:
        reasons.append("actuator_comms")
        events.append(Event.FAULT)

    overcurrent = bool(np.any(joint.current_a > safety.overcurrent_a))
    if overcurrent:
        memory.overcurrent_s += period_s
        derate = 0.5
        reasons.append("overcurrent_derate")
        if memory.overcurrent_s >= safety.overcurrent_hold_s:
            reasons.append("overcurrent")
            events.append(Event.FAULT)
    else:
        memory.overcurrent_s = 0.0

    peak_temp = float(np.max(joint.temperature_c))
    if peak_temp >= safety.temp_trip_c:
        reasons.append("overtemperature")
        events.append(Event.FAULT)
    elif peak_temp >= safety.temp_warn_c:
        reasons.append("overtemperature_warn")
        sit_down = True

    for index in range(joint.size):
        position = float(joint.position[index])
        if position < soft_lower[index] or position > soft_upper[index]:
            reasons.append("joint_limit")
            events.append(Event.FAULT)
            break
    speeds = joint_speed_limits(robot, safety.speed_trip_factor)
    for index, limit in enumerate(speeds):
        if abs(float(joint.velocity[index])) > limit:
            reasons.append("joint_speed")
            events.append(Event.FAULT)
            break

    roll, pitch = tilt_angles(imu.projected_gravity)
    if abs(roll) > safety.tilt_rad or abs(pitch) > safety.tilt_rad:
        reasons.append("tilt")
        if state in (State.WALK, State.STAND):
            events.append(Event.FALL)
        elif state not in (State.IDLE, State.BOOT, State.ESTOP, State.FAULT, State.RECOVER):
            events.append(Event.FAULT)

    if lateness_s > safety.late_tick_s:
        memory.late_ticks += 1
    else:
        memory.late_ticks = 0
    if lateness_s > safety.fatal_overrun_s or memory.late_ticks >= safety.consecutive_late_ticks:
        reasons.append("overrun")
        events.append(Event.FAULT)
    if watchdog_tripped:
        reasons.append("watchdog")
        events.append(Event.FAULT)

    if operator_age_s >= safety.teleop_stand_s and state is State.WALK:
        reasons.append("teleop_loss")
        events.append(Event.TELEOP_LOSS)
    elif operator_age_s >= safety.teleop_zero_s and state is State.WALK:
        reasons.append("teleop_zero")
        zero_velocity = True

    gyro = float(np.linalg.norm(imu.angular_velocity))
    joint_speed = float(np.max(np.abs(joint.velocity))) if joint.size else 0.0
    if state is State.RECOVER and gyro < safety.still_gyro_rad_s and joint_speed < safety.still_joint_rad_s:
        memory.still_s += period_s
    else:
        memory.still_s = 0.0
    still = memory.still_s >= safety.still_hold_s
    if sit_down:
        memory.sit_latched = True
    memory.reasons = reasons
    return Assessment(tuple(events), derate, zero_velocity, sit_down or memory.sit_latched, tuple(reasons), still)


def filter_command(
    mode: str,
    measured: JointState,
    requested: JointCommand,
    previous: np.ndarray | None,
    *,
    soft_lower: np.ndarray,
    soft_upper: np.ndarray,
    torque_cap: np.ndarray,
    max_rate_rad_s: float,
    period_s: float,
    derate: float,
    damping_kd: float,
) -> JointCommand:
    size = measured.size
    measured_q = np.where(np.isfinite(measured.position), measured.position, 0.0)
    measured_qd = np.where(np.isfinite(measured.velocity), measured.velocity, 0.0)
    if mode == "off":
        command = zeros_command(size, enabled=False)
        command.position = _clamp(measured_q, soft_lower, soft_upper)
        return command
    if mode == "damp":
        command = zeros_command(size, enabled=True)
        command.position = _clamp(measured_q, soft_lower, soft_upper)
        command.kd[:] = damping_kd
        _cap_torque(command, measured_q, measured_qd, torque_cap * derate)
        return command

    position = np.array(requested.position, dtype=float, copy=True)
    velocity = np.array(requested.velocity, dtype=float, copy=True)
    kp = np.array(requested.kp, dtype=float, copy=True)
    kd = np.array(requested.kd, dtype=float, copy=True)
    torque = np.array(requested.torque_ff, dtype=float, copy=True)
    if not (
        np.all(np.isfinite(position))
        and np.all(np.isfinite(velocity))
        and np.all(np.isfinite(kp))
        and np.all(np.isfinite(kd))
        and np.all(np.isfinite(torque))
    ):
        return filter_command(
            "damp",
            measured,
            requested,
            previous,
            soft_lower=soft_lower,
            soft_upper=soft_upper,
            torque_cap=torque_cap,
            max_rate_rad_s=max_rate_rad_s,
            period_s=period_s,
            derate=derate,
            damping_kd=damping_kd,
        )
    position = _clamp(position, soft_lower, soft_upper)
    if previous is not None and np.all(np.isfinite(previous)):
        step = max_rate_rad_s * period_s
        delta = np.clip(position - previous, -step, step)
        position = _clamp(previous + delta, soft_lower, soft_upper)
    kp = np.clip(kp, 0.0, 500.0)
    kd = np.clip(kd, 0.0, 50.0)
    command = JointCommand(position, velocity, kp, kd, torque, requested.enabled)
    _cap_torque(command, measured_q, measured_qd, torque_cap * derate)
    return command


def _clamp(values: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    return np.minimum(upper, np.maximum(lower, values))


def _cap_torque(
    command: JointCommand,
    measured_q: np.ndarray,
    measured_qd: np.ndarray,
    cap: np.ndarray,
) -> None:
    predicted = (
        command.kp * (command.position - measured_q)
        + command.kd * (command.velocity - measured_qd)
        + command.torque_ff
    )
    scale = np.ones_like(predicted)
    hot = np.abs(predicted) > cap
    scale[hot] = cap[hot] / np.abs(predicted[hot])
    command.kp *= scale
    command.kd *= scale
    command.torque_ff *= scale
