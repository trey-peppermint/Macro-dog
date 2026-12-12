# SPDX-License-Identifier: Apache-2.0

"""Actuator-space plant for tests. It tracks commands and can drop torque."""

from __future__ import annotations

from macrodog_runtime.hal.types import ActuatorCommand, ActuatorState


class MockActuatorBus:
    """One SocketCAN bus worth of RS02s. Ids are powered in parallel, not in a chain."""

    def __init__(self, actuator_ids: list[int], timeout_s: float) -> None:
        self.ids = list(actuator_ids)
        self.timeout_s = timeout_s
        self.position = {item: 0.0 for item in self.ids}
        self.velocity = {item: 0.0 for item in self.ids}
        self.torque = {item: 0.0 for item in self.ids}
        self.temperature = {item: 25.0 for item in self.ids}
        self.faults = {item: 0 for item in self.ids}
        self.enabled = {item: False for item in self.ids}
        self.invert = set()
        self.stale_s = 0.0
        self.current_override: float | None = None
        self.last_command_s = 0.0
        self.commanded = False
        self.scans = 0
        self.motion_frames = 0
        self.enable_frames = 0
        self.stop_frames = 0

    def scan(self) -> list[int]:
        self.scans += 1
        return list(self.ids)

    def write(self, commands: dict[int, ActuatorCommand], now_s: float) -> None:
        self.last_command_s = now_s
        self.commanded = True
        for actuator_id, command in commands.items():
            if actuator_id not in self.position:
                continue
            if not command.enable:
                self.stop_frames += 1
                self.enabled[actuator_id] = False
                self.torque[actuator_id] = 0.0
                self.velocity[actuator_id] *= 0.5
                continue
            self.enable_frames += 1
            self.motion_frames += 1
            self.enabled[actuator_id] = True
            error = command.position_rad - self.position[actuator_id]
            if actuator_id in self.invert:
                error = -error
            self.position[actuator_id] += 0.5 * error
            self.velocity[actuator_id] = error / 0.05
            self.torque[actuator_id] = (
                command.kp * (command.position_rad - self.position[actuator_id])
                + command.kd * (command.velocity_rad_s - self.velocity[actuator_id])
                + command.torque_nm
            )

    def read(self, now_s: float) -> dict[int, ActuatorState]:
        if self.commanded and now_s - self.last_command_s > self.timeout_s:
            for actuator_id in self.ids:
                self.enabled[actuator_id] = False
                self.torque[actuator_id] = 0.0
                self.velocity[actuator_id] = 0.0
        timestamp = now_s - self.stale_s
        states: dict[int, ActuatorState] = {}
        for actuator_id in self.ids:
            torque = self.torque[actuator_id]
            if self.current_override is not None:
                torque = self.current_override
            states[actuator_id] = ActuatorState(
                position_rad=self.position[actuator_id],
                velocity_rad_s=self.velocity[actuator_id],
                torque_nm=torque,
                temperature_c=self.temperature[actuator_id],
                fault_flags=self.faults[actuator_id],
                timestamp_s=timestamp,
            )
        return states

    def expire(self, now_s: float) -> None:
        """Model the actuator's own comms timeout after the host stops writing."""

        self.last_command_s = now_s - self.timeout_s - 0.001
        self.commanded = True
        self.read(now_s)
