# SPDX-License-Identifier: Apache-2.0

"""Map joint-space commands onto RS02 actuator frames.

``joint_position_targets`` stays in joint radians. The 1.5:1 knee ratio is
applied only here, on the way to the actuator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from macrodog_contract import RobotParams

from macrodog_runtime.config import ConfigError, HardwareConfig
from macrodog_runtime.hal.types import ActuatorCommand, ActuatorState, JointCommand, JointState


@dataclass(frozen=True)
class JointWire:
    name: str
    bus: str
    can_id: int
    sign: int
    zero_rad: float
    ratio: float
    index: int


class JointMap:
    """One entry per policy joint, in ``robot.joint_names`` order."""

    def __init__(self, robot: RobotParams, hardware: HardwareConfig) -> None:
        unknown = sorted(set(hardware.signs) - set(robot.joint_names))
        if unknown:
            raise ConfigError(f"hardware.toml sign for unknown joint {unknown}")
        missing_bus = sorted(set(binding.bus for binding in robot.bindings) - set(hardware.can_interface))
        if missing_bus:
            raise ConfigError(f"hardware.toml is missing a socketcan interface for {missing_bus}")
        wires: list[JointWire] = []
        for index, binding in enumerate(robot.bindings):
            suffix = binding.name.split("_", 1)[1]
            ratio = robot.knee_ratio if suffix == "knee" else 1.0
            wires.append(
                JointWire(
                    name=binding.name,
                    bus=binding.bus,
                    can_id=binding.can_id,
                    sign=hardware.signs.get(binding.name, 1),
                    zero_rad=hardware.zeros.get(binding.name, 0.0),
                    ratio=ratio,
                    index=index,
                )
            )
        self.robot = robot
        self.wires = tuple(wires)
        self.by_name = {wire.name: wire for wire in wires}

    @property
    def size(self) -> int:
        return len(self.wires)

    def groups(self, command: JointCommand) -> dict[str, dict[int, ActuatorCommand]]:
        grouped: dict[str, dict[int, ActuatorCommand]] = {}
        for wire in self.wires:
            grouped.setdefault(wire.bus, {})[wire.can_id] = self.actuator_command(wire, command)
        return grouped

    def actuator_command(self, wire: JointWire, command: JointCommand) -> ActuatorCommand:
        index = wire.index
        ratio = wire.ratio
        sign = wire.sign
        return ActuatorCommand(
            position_rad=sign * float(command.position[index]) * ratio + wire.zero_rad,
            velocity_rad_s=sign * float(command.velocity[index]) * ratio,
            kp=float(command.kp[index]) / (ratio * ratio),
            kd=float(command.kd[index]) / (ratio * ratio),
            torque_nm=sign * float(command.torque_ff[index]) / ratio,
            enable=command.enabled,
        )

    def joint_state(
        self,
        samples: dict[str, dict[int, ActuatorState]],
        now_s: float,
        *,
        torque_constant_nm_per_a: float = 1.22,
    ) -> JointState:
        size = self.size
        position = np.zeros(size)
        velocity = np.zeros(size)
        torque = np.zeros(size)
        temperature = np.zeros(size)
        current = np.zeros(size)
        ages = np.full(size, 1.0e9)
        kt = torque_constant_nm_per_a if torque_constant_nm_per_a > 0.0 else 1.22
        for wire in self.wires:
            sample = samples.get(wire.bus, {}).get(wire.can_id)
            if sample is None:
                continue
            ratio = wire.ratio
            sign = wire.sign
            position[wire.index] = sign * (sample.position_rad - wire.zero_rad) / ratio
            velocity[wire.index] = sign * sample.velocity_rad_s / ratio
            torque[wire.index] = sign * sample.torque_nm * ratio
            temperature[wire.index] = sample.temperature_c
            motor_torque = sample.torque_nm
            current[wire.index] = abs(motor_torque) / kt
            ages[wire.index] = max(0.0, now_s - sample.timestamp_s)
        return JointState(position, velocity, torque, temperature, current, ages)
