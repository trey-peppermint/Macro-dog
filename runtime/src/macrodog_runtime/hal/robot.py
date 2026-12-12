# SPDX-License-Identifier: Apache-2.0

"""Joint-space facades. Hardware applies the knee ratio; sim does not."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from macrodog_contract import RobotParams

from macrodog_runtime.config import HardwareConfig
from macrodog_runtime.hal.buses.mock import MockActuatorBus
from macrodog_runtime.hal.buses.robstride import (
    decode_feedback,
    encode_motion,
    encode_stop,
    encode_zero,
)
from macrodog_runtime.hal.buses.socketcan import SocketCANPort
from macrodog_runtime.hal.imus.mock import MockImu, MockPower
from macrodog_runtime.hal.joint_map import JointMap
from macrodog_runtime.hal.types import (
    ActuatorCommand,
    ActuatorState,
    ImuSample,
    JointCommand,
    JointState,
)


class HardwareRobot:
    """RS02s on two SocketCAN buses. Each id is enabled on its own; power is not chained."""

    def __init__(
        self,
        joint_map: JointMap,
        buses: dict[str, object],
        *,
        torque_constant_nm_per_a: float,
    ) -> None:
        self.joint_map = joint_map
        self.buses = buses
        self.torque_constant_nm_per_a = torque_constant_nm_per_a

    def scan(self) -> dict[str, list[int]]:
        found: dict[str, list[int]] = {}
        for name, bus in self.buses.items():
            found[name] = list(bus.scan())  # type: ignore[attr-defined]
        return found

    def read(self, now_s: float) -> JointState:
        samples: dict[str, dict[int, ActuatorState]] = {}
        for name, bus in self.buses.items():
            samples[name] = bus.read(now_s)  # type: ignore[attr-defined]
        return self.joint_map.joint_state(
            samples,
            now_s,
            torque_constant_nm_per_a=self.torque_constant_nm_per_a,
        )

    def write(self, command: JointCommand, now_s: float) -> None:
        for name, grouped in self.joint_map.groups(command).items():
            self.buses[name].write(grouped, now_s)  # type: ignore[attr-defined]


class RobstrideBus:
    """One real SocketCAN port speaking the RS02 frame codec."""

    def __init__(self, interface: str, actuator_ids: list[int]) -> None:
        self.interface = interface
        self.ids = list(actuator_ids)
        self._port: SocketCANPort | None = None
        self._latest: dict[int, ActuatorState] = {}

    def open(self) -> None:
        self._port = SocketCANPort(self.interface)

    def close(self) -> None:
        if self._port is not None:
            self._port.close()
            self._port = None

    def scan(self) -> list[int]:
        found: list[int] = []
        for actuator_id in self.ids:
            # Feedback request only. Enabling a motor is a separate command.
            self._send((2 << 24) | actuator_id, bytes(8))
        for can_id, payload in self._drain():
            decoded = decode_feedback(can_id, payload)
            if decoded is not None:
                found.append(int(decoded["motor_id"]))
        return found

    def write(self, commands: dict[int, ActuatorCommand], now_s: float) -> None:
        del now_s
        for actuator_id, command in commands.items():
            if not command.enable:
                can_id, data = encode_stop(actuator_id)
            else:
                can_id, data = encode_motion(
                    actuator_id,
                    command.position_rad,
                    command.velocity_rad_s,
                    command.kp,
                    command.kd,
                    command.torque_nm,
                )
            self._send(can_id, data)
        self._absorb()

    def read(self, now_s: float) -> dict[int, ActuatorState]:
        self._absorb()
        return {
            actuator_id: self._latest.get(
                actuator_id,
                ActuatorState(0.0, 0.0, 0.0, 0.0, 0, now_s - 1.0e9),
            )
            for actuator_id in self.ids
        }

    def set_zero(self, actuator_id: int) -> None:
        can_id, data = encode_zero(actuator_id)
        self._send(can_id, data)

    def _send(self, can_id: int, data: bytes) -> None:
        if self._port is None:
            raise RuntimeError("SocketCAN port is not open")
        self._port.send(can_id, data)

    def _drain(self) -> list[tuple[int, bytes]]:
        if self._port is None:
            return []
        return self._port.drain()

    def _absorb(self) -> None:
        for can_id, payload in self._drain():
            decoded = decode_feedback(can_id, payload)
            if decoded is None:
                continue
            motor_id = int(decoded["motor_id"])
            self._latest[motor_id] = ActuatorState(
                position_rad=float(decoded["position_rad"]),
                velocity_rad_s=float(decoded["velocity_rad_s"]),
                torque_nm=float(decoded["torque_nm"]),
                temperature_c=float(decoded["temperature_c"]),
                fault_flags=int(decoded["fault"]),
                timestamp_s=__import__("time").monotonic(),
            )


class MockPlant:
    def __init__(self, robot: RobotParams, hardware: HardwareConfig, period_s: float, safety_kt: float) -> None:
        self.imu = MockImu()
        self.power = MockPower(robot.battery.nominal_v)
        timeout = 3.0 * period_s
        self.buses: dict[str, MockActuatorBus] = {}
        for binding in robot.bindings:
            self.buses.setdefault(binding.bus, MockActuatorBus([], timeout))
            if binding.can_id not in self.buses[binding.bus].ids:
                self.buses[binding.bus].ids.append(binding.can_id)
                self.buses[binding.bus].position[binding.can_id] = 0.0
                self.buses[binding.bus].velocity[binding.can_id] = 0.0
                self.buses[binding.bus].torque[binding.can_id] = 0.0
                self.buses[binding.bus].temperature[binding.can_id] = 25.0
                self.buses[binding.bus].faults[binding.can_id] = 0
                self.buses[binding.bus].enabled[binding.can_id] = False
        self.joint_map = JointMap(robot, hardware)
        self.robot = HardwareRobot(
            self.joint_map,
            self.buses,
            torque_constant_nm_per_a=safety_kt,
        )
        self.home_default()

    def set_temperature(self, celsius: float) -> None:
        for bus in self.buses.values():
            for actuator_id in bus.ids:
                bus.temperature[actuator_id] = celsius

    def set_joint_position(self, name: str, radians: float) -> None:
        wire = self.joint_map.by_name[name]
        bus = self.buses[wire.bus]
        bus.position[wire.can_id] = wire.sign * radians * wire.ratio + wire.zero_rad

    def set_joint_velocity(self, name: str, radians_per_s: float) -> None:
        wire = self.joint_map.by_name[name]
        bus = self.buses[wire.bus]
        bus.velocity[wire.can_id] = wire.sign * radians_per_s * wire.ratio

    def set_motor_current(self, amps: float | None) -> None:
        """Hold a reported motor current. ``None`` returns to the tracking torque."""

        kt = self.robot.torque_constant_nm_per_a
        override = None if amps is None else amps * kt
        for bus in self.buses.values():
            bus.current_override = override

    def home_default(self) -> None:
        for wire in self.joint_map.wires:
            default = self.joint_map.robot.default_position_rad[wire.index]
            self.buses[wire.bus].position[wire.can_id] = (
                wire.sign * default * wire.ratio + wire.zero_rad
            )


class SimPlant:
    """MuJoCo joints in joint space. The knee transmission stays inside the model."""

    def __init__(self, model_path: Path, robot: RobotParams, substeps: int) -> None:
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.substeps = substeps
        self.power = MockPower(robot.battery.nominal_v)
        self.joint_ids: list[int] = []
        self.qpos_adr: list[int] = []
        self.dof_adr: list[int] = []
        for name in robot.joint_names:
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                raise RuntimeError(f"sim model is missing joint {name}")
            self.joint_ids.append(int(joint_id))
            self.qpos_adr.append(int(self.model.jnt_qposadr[joint_id]))
            self.dof_adr.append(int(self.model.jnt_dofadr[joint_id]))
        self._enabled = False
        self.head_qpos = []
        self.head_dof = []
        head_ids = [
            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name))
            for name in robot.head_joint_names
        ]
        if head_ids and all(joint_id >= 0 for joint_id in head_ids):
            for joint_id in head_ids:
                self.head_qpos.append(int(self.model.jnt_qposadr[joint_id]))
                self.head_dof.append(int(self.model.jnt_dofadr[joint_id]))
        elif any(joint_id >= 0 for joint_id in head_ids):
            raise RuntimeError("sim model has only part of the head bus")
        self.head_target = np.array(
            [robot.head_joint_spec(name).default_rad for name in robot.head_joint_names],
            dtype=float,
        )
        self.head_kp = 8.0
        self.head_kd = 0.4
        self.set_pose(np.array(robot.default_position_rad, dtype=float))

    def set_pose(self, position: np.ndarray) -> None:
        for index, address in enumerate(self.qpos_adr):
            self.data.qpos[address] = position[index]
        self.mj.mj_forward(self.model, self.data)

    def scan(self) -> dict[str, list[int]]:
        return {"sim": self.joint_ids}

    def read_head(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.head_qpos:
            zeros = np.zeros(self.head_target.shape[0], dtype=float)
            return zeros, zeros.copy()
        position = np.array([self.data.qpos[adr] for adr in self.head_qpos], dtype=float)
        velocity = np.array([self.data.qvel[adr] for adr in self.head_dof], dtype=float)
        return position, velocity

    def read_joints(self, now_s: float) -> JointState:
        self.mj.mj_forward(self.model, self.data)
        size = len(self.joint_ids)
        position = np.array([self.data.qpos[adr] for adr in self.qpos_adr], dtype=float)
        velocity = np.array([self.data.qvel[adr] for adr in self.dof_adr], dtype=float)
        torque = np.array([self.data.qfrc_actuator[adr] for adr in self.dof_adr], dtype=float)
        return JointState(
            position,
            velocity,
            torque,
            np.full(size, 25.0),
            np.zeros(size),
            np.zeros(size),
        )

    def read_imu(self, now_s: float) -> ImuSample:
        self.mj.mj_forward(self.model, self.data)
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        if self.model.njnt > 0 and int(self.model.jnt_type[0]) == int(self.mj.mjtJoint.mjJNT_FREE):
            quat = np.array(self.data.qpos[3:7], dtype=float)
        from macrodog_runtime.hal.imus.fusion import rotate

        world_down = np.array([0.0, 0.0, -1.0])
        # quat is body-to-world, so gravity in the body is R^T * world_down.
        conjugate = np.array([quat[0], -quat[1], -quat[2], -quat[3]])
        gravity = rotate(conjugate, world_down)
        return ImuSample(quat, np.zeros(3), gravity, now_s, True, 0.0)

    def write(self, command: JointCommand) -> None:
        self._enabled = command.enabled
        for _ in range(self.substeps):
            self.data.qfrc_applied[:] = 0.0
            if command.enabled:
                for index, dof in enumerate(self.dof_adr):
                    position = self.data.qpos[self.qpos_adr[index]]
                    velocity = self.data.qvel[dof]
                    tau = (
                        command.kp[index] * (command.position[index] - position)
                        + command.kd[index] * (command.velocity[index] - velocity)
                        + command.torque_ff[index]
                    )
                    self.data.qfrc_applied[dof] = tau
            for index, dof in enumerate(self.head_dof):
                position = self.data.qpos[self.head_qpos[index]]
                velocity = self.data.qvel[dof]
                self.data.qfrc_applied[dof] = (
                    self.head_kp * (self.head_target[index] - position) - self.head_kd * velocity
                )
            self.mj.mj_step(self.model, self.data)
