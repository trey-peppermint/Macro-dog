# SPDX-License-Identifier: Apache-2.0

"""One control process: sensors, safety, state, policy, actuators."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from macrodog_contract import (
    action_layout_for,
    load_robot,
    observation_layout_for,
)

from macrodog_runtime.clock import Clock, RealClock, VirtualClock
from macrodog_runtime.config import (
    HardwareConfig,
    RuntimeConfig,
    default_config_dir,
    load_config_dir,
)
from macrodog_runtime.control.command import (
    GaitClock,
    action_is_sane,
    build_observation,
    clip_pose_command,
    clip_velocity_command,
    decode_action,
    observation_terms,
    targets_to_command,
)
from macrodog_runtime.control.safety import (
    Assessment,
    SafetyMemory,
    assess,
    filter_command,
    joint_torque_caps,
    soft_limits,
)
from macrodog_runtime.control.stand import Calibrator, StandController, sit_pose
from macrodog_runtime.control.state_machine import Event, State, apply_events, output_mode
from macrodog_runtime.hal.robot import HardwareRobot, MockPlant, RobstrideBus, SimPlant
from macrodog_runtime.hal.types import (
    ImuSample,
    JointCommand,
    JointState,
    PowerSample,
    hold_command,
    zeros_command,
)
from macrodog_runtime.policy.onnx_policy import Policy, ZeroPolicy, load_policy
from macrodog_runtime.scheduling import prepare_control_thread, sd_notify
from macrodog_runtime.telemetry.recorder import TickLogger
from macrodog_runtime.telemetry.schema import pack_tick
from macrodog_runtime.teleop.messages import OperatorCommand

_BLOCKING = {
    "imu_comms",
    "power_comms",
    "undervoltage",
    "pack_overcurrent",
    "actuator_comms",
    "overcurrent",
    "overtemperature",
    "joint_limit",
    "joint_speed",
    "overrun",
    "watchdog",
    "policy",
}


@dataclass
class TickResult:
    state: State
    enabled: bool
    reasons: tuple[str, ...]


class Watchdog:
    def __init__(self, timeout_s: float, clock: Clock) -> None:
        self.timeout_s = timeout_s
        self.clock = clock
        self.last = clock.monotonic()

    def kick(self) -> None:
        self.last = self.clock.monotonic()
        sd_notify("WATCHDOG=1")

    def tripped(self, now_s: float) -> bool:
        return now_s - self.last > self.timeout_s


class ControlApp:
    def __init__(
        self,
        *,
        config_dir: Path | None = None,
        mode: str | None = None,
        policy_path: Path | None = None,
        model_path: Path | None = None,
        clock: Clock | None = None,
        log_path: Path | None = None,
    ) -> None:
        folder = config_dir if config_dir is not None else default_config_dir()
        self.hardware, self.safety, runtime = load_config_dir(folder)
        if mode is not None:
            runtime = RuntimeConfig(
                mode=mode,
                policy_path=runtime.policy_path,
                model_path=runtime.model_path,
                log_dir=runtime.log_dir,
                lockstep=runtime.lockstep,
                sim_substeps=runtime.sim_substeps,
            )
        self.runtime = runtime
        self.mode = runtime.mode
        self.robot = load_robot()
        self.observation_layout = observation_layout_for(self.robot)
        self.action_layout = action_layout_for(self.robot)
        self.period_s = self.observation_layout.period_s
        self.soft_lower, self.soft_upper = soft_limits(self.robot, self.safety.soft_margin_rad)
        self._soft_lower_a = np.array(self.soft_lower)
        self._soft_upper_a = np.array(self.soft_upper)
        self.torque_cap = joint_torque_caps(self.robot)
        self._default = np.array(self.robot.default_position_rad, dtype=float)
        self._sit_pose = sit_pose(
            self.robot.joint_names,
            self.robot.default_position_rad,
            knee_extra=self.safety.sit_knee_extra_rad,
            hip_pitch_extra=self.safety.sit_hip_pitch_extra_rad,
            lower=self.soft_lower,
            upper=self.soft_upper,
        )
        self.clock = clock if clock is not None else _clock_for(runtime)
        self.plant: MockPlant | None = None
        self.sim: SimPlant | None = None
        self._hw: HardwareRobot | None = None
        self._open_backend(runtime, model_path)
        chosen = policy_path
        if chosen is None and runtime.policy_path:
            chosen = Path(runtime.policy_path)
        if chosen is not None:
            self.policy: Policy | None = load_policy(
                chosen,
                self.robot,
                self.observation_layout,
                self.action_layout,
                self.safety,
            )
        elif self.mode == "hw":
            self.policy = None
        else:
            self.policy = ZeroPolicy(self.action_layout.size)
        self.state = State.BOOT
        self.memory = SafetyMemory()
        self.command = OperatorCommand()
        self._previous_buttons = OperatorCommand()
        self.hold_operator = self.mode != "hw"
        self._pending_sit = False
        self._activity = "hold"
        self._walk_started = 0.0
        self.stand = StandController()
        self.calibrator = Calibrator(self.robot.joint_names)
        self.gait_clock = GaitClock(self.safety)
        self.last_action = np.zeros(self.action_layout.size, dtype=float)
        n_head = len(self.robot.head_joint_names)
        self.head_position = np.zeros(n_head, dtype=float)
        self.head_velocity = np.zeros(n_head, dtype=float)
        self.head_target = np.array(
            [self.robot.head_joint_spec(name).default_rad for name in self.robot.head_joint_names],
            dtype=float,
        )
        self.head_default = tuple(self.head_target.tolist())
        self.last_command = zeros_command(self.action_layout.size, enabled=False)
        self.last_observation = np.zeros(self.observation_layout.size, dtype=float)
        self.fault_reasons: tuple[str, ...] = ()
        self.watchdog = Watchdog(self.safety.watchdog_timeout_s, self.clock)
        self.logger = TickLogger(log_path, record_size=_record_size(self))
        self.sequence = 0
        self.stop_requested = False
        self._booted = False

    def boot(self) -> State:
        self.state = State.BOOT
        reasons: list[str] = []
        if self.robot.pdb.motor_power_topology != "central_star":
            reasons.append("motor power is not the central PDB star")
        if self.mode != "sim":
            scan = self._scan()
            expected: dict[str, set[int]] = {}
            for binding in self.robot.bindings:
                expected.setdefault(binding.bus, set()).add(binding.can_id)
            for bus, ids in expected.items():
                if set(scan.get(bus, [])) != ids:
                    reasons.append(f"bus scan mismatch on {bus}")
        imu = self._read_imu(self.clock.monotonic())
        power = self._read_power(self.clock.monotonic())
        if not imu.healthy:
            reasons.append("imu")
        if not power.healthy or power.pack_voltage_v <= self.robot.battery.trip_v:
            reasons.append("battery")
        self.fault_reasons = tuple(reasons)
        self.state = State.FAULT if reasons else State.IDLE
        self.last_command = zeros_command(self.action_layout.size, enabled=False)
        self._write(self.last_command)
        if self.mode == "hw":
            prepare_control_thread(self.hardware.control_core)
        self.watchdog.kick()
        self._booted = True
        sd_notify("READY=1")
        return self.state

    def submit(self, **fields: object) -> None:
        data = {
            "vx": self.command.vx,
            "vy": self.command.vy,
            "yaw": self.command.yaw,
            "height": self.command.height,
            "pitch": self.command.pitch,
            "gait": self.command.gait,
        }
        data.update(fields)
        self.command = OperatorCommand(
            vx=float(data["vx"]),
            vy=float(data["vy"]),
            yaw=float(data["yaw"]),
            height=float(data["height"]),
            pitch=float(data["pitch"]),
            gait=str(data["gait"]),
            request_stand=bool(fields.get("stand", False)),
            request_walk=bool(fields.get("walk", False)),
            request_sit=bool(fields.get("sit", False)),
            request_calibrate=bool(fields.get("calibrate", False)),
            estop=bool(fields.get("estop", False)),
            reset=bool(fields.get("reset", False)),
            ack=bool(fields.get("ack", False)),
            timestamp_s=self.clock.monotonic(),
        )

    def tick(self, lateness_s: float = 0.0) -> TickResult:
        if not self._booted:
            self.boot()
        now = self.clock.monotonic()
        joint = self._read_joint(now)
        imu = self._read_imu(now)
        power = self._read_power(now)
        operator_age = 0.0 if self.hold_operator else max(0.0, now - self.command.timestamp_s)
        assessment = assess(
            state=self.state,
            joint=joint,
            imu=imu,
            power=power,
            operator_age_s=operator_age,
            lateness_s=lateness_s,
            watchdog_tripped=self.watchdog.tripped(now),
            now_s=now,
            period_s=self.period_s,
            safety=self.safety,
            robot=self.robot,
            memory=self.memory,
            soft_lower=self.soft_lower,
            soft_upper=self.soft_upper,
        )
        events = list(assessment.events)
        events.extend(self._button_events(assessment))
        if self.state is State.STAND and self._activity == "sit" and self.stand.arrived(
            joint.position,
            now,
            self.safety.stand_duration_s,
            self.safety.stand_arrive_tol_rad,
        ):
            events.append(Event.REQUEST_SIT)
        previous = self.state
        cause_clear = not (set(assessment.reasons) & _BLOCKING)
        self.state = apply_events(
            self.state,
            events,
            still=assessment.still,
            cause_clear=cause_clear,
        )
        self._enter(previous, joint.position, now)
        if self.state is State.STAND and self._pending_sit and self._activity != "sit":
            self._activity = "sit"
            self.stand.start(joint.position, self._sit_pose, now)
        command, action, observation, policy_fault = self._command(
            now, joint, imu, assessment
        )
        if policy_fault:
            self.state = apply_events(self.state, [Event.FAULT], cause_clear=False)
            self.fault_reasons = ("policy",)
        mode = output_mode(self.state, self.memory.fault_ticks, self.safety.fault_damp_ticks)
        allowed = filter_command(
            mode,
            joint,
            command,
            self.memory.last_position,
            soft_lower=self._soft_lower_a,
            soft_upper=self._soft_upper_a,
            torque_cap=self.torque_cap,
            max_rate_rad_s=self.safety.max_target_rate_rad_s,
            period_s=self.period_s,
            derate=assessment.derate,
            damping_kd=self.safety.damping_kd,
        )
        self._write(allowed)
        self.last_command = allowed
        self.last_observation = observation
        self.last_action = action
        self.memory.last_position = allowed.position.copy()
        if self.state is State.FAULT:
            self.memory.fault_ticks += 1
        else:
            self.memory.fault_ticks = 0
        self._log(now, joint, imu, power, observation, action, allowed)
        self.watchdog.kick()
        self.sequence += 1
        if assessment.reasons:
            self.fault_reasons = assessment.reasons
        return TickResult(self.state, allowed.enabled, assessment.reasons)

    def close(self) -> None:
        self.logger.close()
        if self._hw is not None:
            for bus in self._hw.buses.values():
                close = getattr(bus, "close", None)
                if close is not None:
                    close()

    def _command(
        self,
        now: float,
        joint: JointState,
        imu: ImuSample,
        assessment: Assessment,
    ) -> tuple[JointCommand, np.ndarray, np.ndarray, bool]:
        zero_velocity = assessment.zero_velocity
        velocity = clip_velocity_command(
            self.command.vx,
            self.command.vy,
            self.command.yaw,
            zero=zero_velocity,
        )
        pose = clip_pose_command(self.command.height, self.command.pitch)
        gait_name = self.command.gait if self.state is State.WALK else "stand"
        clock = self.gait_clock.advance(self.period_s, gait_name)
        terms = observation_terms(
            angular_velocity=imu.angular_velocity,
            projected_gravity=imu.projected_gravity,
            velocity_cmd=velocity,
            pose_cmd=pose,
            gait_cmd=self.gait_clock.one_hot(gait_name),
            gait_clock=clock,
            joint_position=joint.position,
            joint_velocity=joint.velocity,
            last_action=self.last_action,
            default_position=self.robot.default_position_rad,
            head_position=self._head_position(),
            head_velocity=self._head_velocity(),
            head_target=self.head_target,
            head_default=self.head_default,
        )
        observation = np.array(build_observation(terms, self.observation_layout), dtype=float)
        action = self.last_action.copy()
        if self.state is State.CALIBRATE:
            return (
                self.calibrator.sample(
                    joint.position,
                    jog_rad=self.safety.calibrate_jog_rad,
                    kp=self.safety.calibrate_kp,
                    kd=self.safety.calibrate_kd,
                    ticks=self.safety.calibrate_ticks,
                ),
                action,
                observation,
                False,
            )
        if self.state is State.STAND:
            position, blend = self.stand.sample(now, self.safety.stand_duration_s)
            return (
                hold_command(
                    position,
                    kp=self.safety.stand_kp * max(blend, 0.05),
                    kd=self.safety.stand_kd,
                    enabled=True,
                ),
                action,
                observation,
                False,
            )
        if self.state is not State.WALK:
            return zeros_command(self.action_layout.size, enabled=False), action, observation, False
        if self.policy is None:
            return zeros_command(self.action_layout.size, enabled=False), action, observation, True
        raw = np.asarray(self.policy.infer(observation.astype(np.float32)), dtype=float).reshape(-1)
        if not action_is_sane(raw, self.safety.action_sanity_abs, self.action_layout.size):
            return zeros_command(self.action_layout.size, enabled=False), action, observation, True
        clip = self.safety.action_clip
        kp = self.safety.policy_kp
        kd = self.safety.policy_kd
        if hasattr(self.policy, "clip"):
            clip = float(self.policy.clip)  # type: ignore[attr-defined]
        targets = decode_action(
            raw,
            self.robot,
            self.action_layout,
            lower_rad=self.soft_lower,
            upper_rad=self.soft_upper,
            clip=clip,
        )
        command = targets_to_command(targets, kp=kp, kd=kd)
        if hasattr(self.policy, "kp"):
            command.kp = np.array(self.policy.kp, dtype=float)  # type: ignore[attr-defined]
            command.kd = np.array(self.policy.kd, dtype=float)  # type: ignore[attr-defined]
        if self.safety.walk_ramp_s > 0.0:
            blend = min(1.0, max(0.0, (now - self._walk_started) / self.safety.walk_ramp_s))
            command.position = (1.0 - blend) * self._default + blend * command.position
        return command, raw, observation, False

    def _button_events(self, assessment: Assessment) -> list[Event]:
        events: list[Event] = []
        command = self.command
        if command.estop:
            events.append(Event.ESTOP)
        if command.reset and not self._previous_buttons.reset:
            events.append(Event.RESET)
        if command.ack and not self._previous_buttons.ack:
            events.append(Event.OPERATOR_ACK)
        if command.request_calibrate and not self._previous_buttons.request_calibrate:
            events.append(Event.REQUEST_CALIBRATE)
        if command.request_stand and not self._previous_buttons.request_stand:
            events.append(Event.REQUEST_STAND)
        # Hardware does not start walking until a contract-matching policy is loaded.
        if (
            command.request_walk
            and not self._previous_buttons.request_walk
            and not (self.mode == "hw" and self.policy is None)
        ):
            events.append(Event.REQUEST_WALK)
        if command.request_sit and not self._previous_buttons.request_sit:
            events.append(Event.REQUEST_SIT)
            self._pending_sit = True
        if assessment.sit_down and self.state in (State.WALK, State.STAND):
            self._pending_sit = True
            if self.state is State.WALK:
                events.append(Event.REQUEST_SIT)
        if self.state is State.CALIBRATE and self.calibrator.failed:
            events.append(Event.FAULT)
        elif self.state is State.CALIBRATE and self.calibrator.done and self.calibrator.active:
            events.append(Event.CALIBRATE_DONE)
        self._previous_buttons = command
        return events

    def _enter(self, previous: State, measured: np.ndarray, now_s: float) -> None:
        if self.state is State.STAND and previous is not State.STAND:
            target = self._sit_pose if self._pending_sit else self._default
            self._activity = "sit" if self._pending_sit else "hold"
            self.stand.start(measured, target, now_s)
        if self.state is State.WALK and previous is not State.WALK:
            self._walk_started = now_s
        if self.state is State.CALIBRATE and previous is not State.CALIBRATE:
            self.calibrator.start(measured)
        if self.state is State.RECOVER and previous is not State.RECOVER:
            self.memory.still_s = 0.0
        if self.state is State.IDLE and previous is not State.IDLE:
            self._pending_sit = False
            self.memory.sit_latched = False

    def _head_position(self) -> np.ndarray:
        plant = self.sim
        if plant is not None and hasattr(plant, "read_head"):
            position, velocity = plant.read_head()
            self.head_position = position
            self.head_velocity = velocity
        return self.head_position

    def _head_velocity(self) -> np.ndarray:
        return self.head_velocity

    def _log(
        self,
        now_s: float,
        joint: JointState,
        imu: ImuSample,
        power: PowerSample,
        observation: np.ndarray,
        action: np.ndarray,
        command: JointCommand,
    ) -> None:
        state_id = list(State).index(self.state)
        record = pack_tick(
            sequence=self.sequence,
            time_ns=int(now_s * 1_000_000_000),
            state=state_id,
            enabled=command.enabled,
            observation=observation,
            action=action,
            position=joint.position,
            velocity=joint.velocity,
            torque=joint.torque,
            command_position=command.position,
            gyro=imu.angular_velocity,
            gravity=imu.projected_gravity,
            voltage=power.pack_voltage_v,
            current=power.pack_current_a,
            estop_latched=power.estop_latched,
        )
        self.logger.push(record, int(now_s * 1_000_000_000))

    def _scan(self) -> dict[str, list[int]]:
        if self.plant is not None:
            return self.plant.robot.scan()
        if self._hw is not None:
            return self._hw.scan()
        return {}

    def _read_joint(self, now_s: float) -> JointState:
        if self.plant is not None:
            return self.plant.robot.read(now_s)
        if self.sim is not None:
            return self.sim.read_joints(now_s)
        assert self._hw is not None
        return self._hw.read(now_s)

    def _read_imu(self, now_s: float) -> ImuSample:
        if self.plant is not None:
            return self.plant.imu.read(now_s)
        if self.sim is not None:
            return self.sim.read_imu(now_s)
        raise RuntimeError("hardware IMU is opened by the hw backend")

    def _read_power(self, now_s: float) -> PowerSample:
        if self.plant is not None:
            return self.plant.power.read(now_s)
        if self.sim is not None:
            return self.sim.power.read(now_s)
        raise RuntimeError("hardware power monitor is opened by the hw backend")

    def _write(self, command: JointCommand) -> None:
        now = self.clock.monotonic()
        if self.plant is not None:
            self.plant.robot.write(command, now)
        elif self.sim is not None:
            self.sim.write(command)
        elif self._hw is not None:
            self._hw.write(command, now)

    def _open_backend(self, runtime: RuntimeConfig, model_path: Path | None) -> None:
        if self.mode == "mock":
            self.plant = MockPlant(
                self.robot,
                self.hardware,
                self.period_s,
                self.safety.torque_constant_nm_per_a,
            )
            return
        if self.mode == "sim":
            path = model_path
            if path is None and runtime.model_path:
                path = Path(runtime.model_path)
            if path is None:
                root = self.robot.path.parent.parent
                for candidate in (root / "sim" / "scene.xml", root / "sim" / "robot.xml"):
                    if candidate.is_file():
                        path = candidate
                        break
            if path is None or not path.is_file():
                raise FileNotFoundError(
                    "sim mode needs sim/scene.xml or sim/robot.xml, or an explicit model path"
                )
            self.sim = SimPlant(path, self.robot, runtime.sim_substeps)
            return
        buses: dict[str, RobstrideBus] = {}
        for binding in self.robot.bindings:
            interface = self.hardware.can_interface.get(binding.bus, binding.bus)
            bus = buses.get(binding.bus)
            if bus is None:
                bus = RobstrideBus(interface, [])
                buses[binding.bus] = bus
            bus.ids.append(binding.can_id)
        for bus in buses.values():
            bus.open()
        joint_map = self.plant.joint_map if self.plant else _joint_map(self.robot, self.hardware)
        self._hw = HardwareRobot(
            joint_map,
            buses,
            torque_constant_nm_per_a=self.safety.torque_constant_nm_per_a,
        )


def _joint_map(robot, hardware: HardwareConfig):
    from macrodog_runtime.hal.joint_map import JointMap

    return JointMap(robot, hardware)


def _clock_for(runtime: RuntimeConfig) -> Clock:
    if runtime.mode == "hw":
        return RealClock()
    if runtime.mode == "sim" and not runtime.lockstep:
        return RealClock()
    return VirtualClock()


def _record_size(app: ControlApp) -> int:
    from macrodog_runtime.telemetry.schema import record_size

    return record_size(app.observation_layout.size, app.action_layout.size)
