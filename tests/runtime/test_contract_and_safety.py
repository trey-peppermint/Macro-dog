# SPDX-License-Identifier: Apache-2.0

"""Contract hooks, joint map, safety filter, and the state machine."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from macrodog_contract import (
    action_layout_for,
    assemble_observation,
    joint_position_targets,
    load_robot,
    observation_layout_for,
)

from macrodog_runtime.config import (
    ConfigError,
    default_config_dir,
    load_hardware,
    load_safety,
)
from macrodog_runtime.control.command import GaitClock, decode_action
from macrodog_runtime.control.safety import (
    Assessment,
    filter_command,
    joint_torque_caps,
    soft_limits,
)
from macrodog_runtime.control.state_machine import Event, State, transition
from macrodog_runtime.hal.joint_map import JointMap
from macrodog_runtime.hal.types import JointCommand, JointState, zeros_command
from macrodog_runtime.tools.doctor import doctor_ok, run_doctor

from conftest import make_app


def test_hardware_walk_needs_a_matching_policy() -> None:
    app = make_app()
    app.submit(walk=True)
    assessment = Assessment((), 1.0, False, False, (), True)
    assert Event.REQUEST_WALK in app._button_events(assessment)

    blocked = make_app()
    blocked.mode = "hw"
    blocked.policy = None
    blocked.submit(walk=True)
    assert Event.REQUEST_WALK not in blocked._button_events(assessment)


def test_loaded_contract_is_version_2() -> None:
    robot = load_robot()
    observation = observation_layout_for(robot)
    action = action_layout_for(robot)
    assert observation.version == 2
    assert observation.size == 71
    assert observation.control_hz == 50.0
    assert tuple(term.name for term in observation.terms) == (
        "base_ang_vel",
        "projected_gravity",
        "velocity_cmd",
        "pose_cmd",
        "gait_cmd",
        "gait_clock",
        "joint_pos",
        "joint_vel",
        "last_action",
        "head_joint_pos",
        "head_joint_vel",
        "head_joint_target",
    )
    assert observation.terms[0].size == 3
    assert sum(term.size for term in observation.terms[:6]) == 17
    assert action.size == 12
    assert action.joint_names == (
        "fl_hip_abduction",
        "fl_hip_pitch",
        "fl_knee",
        "fr_hip_abduction",
        "fr_hip_pitch",
        "fr_knee",
        "rl_hip_abduction",
        "rl_hip_pitch",
        "rl_knee",
        "rr_hip_abduction",
        "rr_hip_pitch",
        "rr_knee",
    )
    assert action.scale_rad == pytest.approx(0.25)
    front = [item.can_id for item in robot.bindings if item.bus == "can0"]
    rear = [item.can_id for item in robot.bindings if item.bus == "can1"]
    assert front == [11, 12, 13, 21, 22, 23]
    assert rear == [31, 32, 33, 41, 42, 43]
    assert robot.pdb.motor_power_topology == "central_star"
    assert robot.knee_ratio == 1.5
    assert set(robot.policy.outside_policy) == {
        "head_yaw",
        "head_pitch",
        "head_roll",
        "ear_left",
        "ear_right",
        "jaw",
        "visor",
        "speaker",
        "microphone",
        "eyes",
        "tail",
        "camera",
    }


def test_decoder_does_not_apply_the_knee_ratio() -> None:
    robot = load_robot()
    action = action_layout_for(robot)
    raw = [0.0] * 12
    knee = robot.joint_names.index("fl_knee")
    hip = robot.joint_names.index("fl_hip_pitch")
    raw[knee] = 1.0
    raw[hip] = 1.0
    lower, upper = soft_limits(robot, 0.05)
    targets = decode_action(
        np.array(raw), robot, action, lower_rad=lower, upper_rad=upper, clip=1.0
    )
    direct = joint_position_targets(
        raw,
        default_rad=robot.default_position_rad,
        lower_rad=lower,
        upper_rad=upper,
        scale_rad=action.scale_rad,
        clip=1.0,
    )
    assert targets == direct
    assert targets[knee] == pytest.approx(robot.default_position_rad[knee] + 0.25)
    assert targets[knee] != pytest.approx(
        (robot.default_position_rad[knee] + 0.25) / 1.5
    )
    hardware = load_hardware(default_config_dir() / "hardware.toml")
    joint_map = JointMap(robot, hardware)
    command = JointCommand(
        np.array(targets),
        np.zeros(12),
        np.ones(12),
        np.ones(12),
        np.zeros(12),
        True,
    )
    knee_wire = joint_map.by_name["fl_knee"]
    hip_wire = joint_map.by_name["fl_hip_pitch"]
    knee_cmd = joint_map.actuator_command(knee_wire, command)
    hip_cmd = joint_map.actuator_command(hip_wire, command)
    assert knee_cmd.position_rad == pytest.approx(targets[knee] * 1.5)
    assert hip_cmd.position_rad == pytest.approx(targets[hip])
    assert knee_cmd.kp == pytest.approx(1.0 / 2.25)
    assert hip_cmd.kp == pytest.approx(1.0)


def test_hardware_toml_has_no_joint_ranges() -> None:
    path = default_config_dir() / "hardware.toml"
    text = path.read_text(encoding="utf-8")
    assert "range_deg" not in text
    assert "can_id" not in text
    hardware = load_hardware(path)
    assert hardware.board == "jetson_orin_nano_super"
    assert hardware.can_interface == {"can0": "can0", "can1": "can1"}
    bad = path.read_text(encoding="utf-8") + "\nrange_deg = [-1, 1]\n"
    target = path.parent / "hardware-bad.toml"
    target.write_text(bad, encoding="utf-8")
    try:
        with pytest.raises(ConfigError):
            load_hardware(target)
    finally:
        target.unlink()


def test_state_machine_covers_every_pair() -> None:
    for state, event in itertools.product(State, Event):
        nxt = transition(state, event, still=True, cause_clear=True)
        assert isinstance(nxt, State)
    assert transition(State.BOOT, Event.BOOT_OK) is State.IDLE
    assert transition(State.IDLE, Event.REQUEST_WALK) is State.IDLE
    assert transition(State.STAND, Event.REQUEST_WALK) is State.WALK
    assert transition(State.WALK, Event.FALL) is State.RECOVER
    assert transition(State.RECOVER, Event.OPERATOR_ACK, still=False) is State.RECOVER
    assert transition(State.RECOVER, Event.OPERATOR_ACK, still=True) is State.IDLE
    assert transition(State.WALK, Event.ESTOP) is State.ESTOP
    assert transition(State.ESTOP, Event.RESET, cause_clear=False) is State.ESTOP
    assert transition(State.ESTOP, Event.RESET, cause_clear=True) is State.IDLE
    assert transition(State.FAULT, Event.RESET, cause_clear=True) is State.IDLE
    assert transition(State.ESTOP, Event.FAULT) is State.ESTOP


def test_safety_filter_rejects_non_finite_actions() -> None:
    app = make_app()
    robot = app.robot
    measured = _measured(robot.default_position_rad)
    safety = load_safety(default_config_dir() / "safety.toml")
    rng = np.random.default_rng(7)
    lower = app._soft_lower_a
    upper = app._soft_upper_a
    cap = joint_torque_caps(robot)
    for _ in range(200):
        action = rng.normal(size=12)
        if rng.random() < 0.15:
            action[int(rng.integers(0, 12))] = rng.choice(
                [np.nan, np.inf, -np.inf, 1.0e6]
            )
        command = _command_from_action(
            app, action, measured, safety.action_clip, safety.action_sanity_abs
        )
        filtered = filter_command(
            "impedance"
            if np.all(np.isfinite(action)) and float(np.max(np.abs(action))) <= 10.0
            else "damp",
            measured,
            command,
            measured.position.copy(),
            soft_lower=lower,
            soft_upper=upper,
            torque_cap=cap,
            max_rate_rad_s=safety.max_target_rate_rad_s,
            period_s=0.02,
            derate=1.0,
            damping_kd=safety.damping_kd,
        )
        assert np.all(np.isfinite(filtered.position))
        assert np.all(np.isfinite(filtered.kp))
        assert np.all(np.isfinite(filtered.kd))
        assert np.all(filtered.position >= lower - 1.0e-9)
        assert np.all(filtered.position <= upper + 1.0e-9)


def test_gait_clock_is_zero_when_standing() -> None:
    clock = GaitClock(load_safety(default_config_dir() / "safety.toml"))
    assert clock.advance(0.02, "stand") == (0.0, 0.0)
    sine, cosine = clock.advance(0.1, "trot")
    assert math.isfinite(sine) and math.isfinite(cosine)


def test_doctor_accepts_the_shipped_config() -> None:
    app = make_app()
    checks = run_doctor(app)
    assert doctor_ok(checks)


def test_observation_hook_rejects_camera_terms() -> None:
    robot = load_robot()
    layout = observation_layout_for(robot)
    terms = {term.name: (0.0,) * term.size for term in layout.terms}
    assert assemble_observation(terms, layout)
    terms["camera"] = (0.0,)
    with pytest.raises(Exception):
        assemble_observation(terms, layout)


def _measured(position: tuple[float, ...]) -> JointState:
    values = np.array(position, dtype=float)
    zeros = np.zeros(values.shape[0])
    return JointState(
        values,
        zeros.copy(),
        zeros.copy(),
        np.full(values.shape[0], 25.0),
        zeros.copy(),
        zeros.copy(),
    )


def _command_from_action(
    app, action, measured, clip: float, sanity: float
) -> JointCommand:
    if (
        not np.all(np.isfinite(action))
        or float(np.nanmax(np.abs(np.where(np.isfinite(action), action, 0.0)))) > sanity
    ):
        return zeros_command(app.action_layout.size, enabled=False)
    if not np.all(np.isfinite(action)):
        return zeros_command(app.action_layout.size, enabled=False)
    targets = decode_action(
        np.where(np.isfinite(action), action, 0.0),
        app.robot,
        app.action_layout,
        lower_rad=app.soft_lower,
        upper_rad=app.soft_upper,
        clip=clip,
    )
    position = np.array(targets)
    return JointCommand(
        position, np.zeros(12), np.full(12, 40.0), np.full(12, 1.5), np.zeros(12), True
    )
