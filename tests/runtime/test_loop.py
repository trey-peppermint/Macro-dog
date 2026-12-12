# SPDX-License-Identifier: Apache-2.0

"""Mock end-to-end loop, cutoffs, and actuator timeout."""

from __future__ import annotations

import math

import numpy as np
import pytest

from macrodog_runtime.control.state_machine import State
from macrodog_runtime.loop import Loop
from macrodog_runtime.policy.onnx_policy import ZeroPolicy

from conftest import make_app


def test_boot_stays_disabled_until_an_operator_acts() -> None:
    app = make_app()
    assert app.boot() is State.IDLE
    assert app.last_command.enabled is False
    for bus in app.plant.buses.values():
        assert not any(bus.enabled.values())
        assert bus.scans == 1
        assert bus.motion_frames == 0


def test_boot_stand_walk_estop() -> None:
    app = make_app()
    app.boot()
    loop = Loop(app, app.clock, app.period_s)
    app.submit(stand=True)
    loop.run(5)
    assert app.state is State.STAND
    assert app.last_command.enabled is True
    loop.run(110)
    assert app.state is State.STAND
    error = np.max(
        np.abs(app._read_joint(app.clock.monotonic()).position - app._default)
    )
    assert error < 0.08
    app.submit(walk=True)
    loop.run(1)
    assert app.state is State.WALK
    calls = app.policy.calls
    assert calls >= 1
    loop.run(8)
    assert app.state is State.WALK
    assert app.policy.calls > calls
    app.submit(estop=True)
    calls = app.policy.calls
    loop.run(1)
    assert app.state is State.ESTOP
    assert app.last_command.enabled is False
    assert app.policy.calls == calls
    assert np.all(np.isfinite(app.last_command.position))


def test_recover_is_a_damped_sink_without_a_second_policy() -> None:
    app = _to_walk()
    calls = app.policy.calls
    app.plant.imu.roll = math.radians(70.0)
    app.tick()
    assert app.state is State.RECOVER
    assert app.policy.calls == calls
    assert app.last_command.enabled is True
    assert np.all(app.last_command.kp == 0.0)
    assert np.all(app.last_command.kd > 0.0)
    app.submit(ack=True)
    app.tick()
    assert app.state is State.RECOVER
    app.plant.imu.roll = 0.0
    Loop(app, app.clock, app.period_s).run(25)
    assert app.state is State.RECOVER
    from macrodog_runtime.teleop.messages import OperatorCommand

    app._previous_buttons = OperatorCommand()
    app.submit(ack=True)
    app.tick()
    assert app.state is State.IDLE
    assert app.last_command.enabled is False


def test_each_cutoff_has_a_safe_response() -> None:
    cases = [
        (
            "tilt",
            lambda app: setattr(app.plant.imu, "roll", math.radians(70)),
            State.RECOVER,
        ),
        ("imu", lambda app: setattr(app.plant.imu, "stale_s", 0.05), State.FAULT),
        ("actuator", _stale_actuators, State.FAULT),
        ("temperature", lambda app: app.plant.set_temperature(110.0), State.FAULT),
        (
            "undervoltage",
            lambda app: setattr(app.plant.power, "voltage", 39.0),
            State.FAULT,
        ),
        (
            "pack_current",
            lambda app: setattr(app.plant.power, "current", 50.0),
            State.FAULT,
        ),
        (
            "joint_limit",
            lambda app: app.plant.set_joint_position("fl_knee", 0.0),
            State.FAULT,
        ),
        (
            "joint_speed",
            lambda app: app.plant.set_joint_velocity("fl_hip_pitch", 50.0),
            State.FAULT,
        ),
        ("watchdog", lambda app: app.clock.advance(1.0), State.FAULT),
        ("policy", _nan_policy, State.FAULT),
    ]
    for name, inject, expected in cases:
        app = _to_walk()
        inject(app)
        app.tick()
        assert app.state is expected, name
        assert np.all(np.isfinite(app.last_command.position))
        assert np.all(app.last_command.position >= app._soft_lower_a - 1e-9)
        assert np.all(app.last_command.position <= app._soft_upper_a + 1e-9)


def test_overcurrent_derates_then_faults() -> None:
    app = _to_walk()
    app.plant.set_motor_current(20.0)
    Loop(app, app.clock, app.period_s).run(4)
    assert app.state is State.WALK
    Loop(app, app.clock, app.period_s).run(2)
    assert app.state is State.FAULT
    assert np.all(np.isfinite(app.last_command.position))


def test_warnings_sit_down() -> None:
    for inject in (
        lambda app: setattr(app.plant.power, "voltage", 41.0),
        lambda app: app.plant.set_temperature(85.0),
    ):
        app = _to_walk()
        inject(app)
        Loop(app, app.clock, app.period_s).run(140)
        assert app.state is State.IDLE
        assert app.last_command.enabled is False


def test_teleop_timeout_zeros_then_stands() -> None:
    app = _to_walk()
    app.submit(walk=True, vx=0.4)
    app.hold_operator = False
    app.command.timestamp_s = app.clock.monotonic() - 0.4
    app.tick()
    assert app.state is State.WALK
    assert app.last_observation[6] == pytest.approx(0.0)
    app.command.timestamp_s = app.clock.monotonic() - 2.1
    app.tick()
    assert app.state is State.STAND


def test_overrun_and_repeated_lateness() -> None:
    app = _to_walk()
    app.clock.pending_stall = 0.05
    Loop(app, app.clock, app.period_s).run(2)
    assert app.state is State.FAULT

    app = _to_walk()
    app.clock.stall_s = 0.002
    Loop(app, app.clock, app.period_s).run(4)
    assert app.state is State.FAULT


def test_actuator_timeout_drops_torque_without_the_host() -> None:
    app = make_app()
    app.boot()
    app.submit(stand=True)
    Loop(app, app.clock, app.period_s).run(3)
    assert any(any(bus.enabled.values()) for bus in app.plant.buses.values())
    now = app.clock.monotonic() + 1.0
    for bus in app.plant.buses.values():
        bus.expire(now)
        assert not any(bus.enabled.values())
        assert all(value == 0.0 for value in bus.torque.values())


def test_calibrate_returns_to_idle_with_torque_off() -> None:
    from macrodog_runtime.tools.calibrate import calibrate

    app = make_app()
    assert calibrate(app) is State.IDLE
    assert app.last_command.enabled is False


def test_walk_without_a_policy_faults() -> None:
    from macrodog_runtime.teleop.messages import OperatorCommand

    app = _to_walk()
    app.policy = None
    app.state = State.STAND
    app._previous_buttons = OperatorCommand()
    app.submit(walk=True)
    app.tick()
    assert app.state is State.FAULT


def test_tick_uses_contract_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    import macrodog_runtime.control.command as command

    observations: list[int] = []
    actions: list[int] = []
    real_obs = command.assemble_observation
    real_targets = command.joint_position_targets

    def observe(*args, **kwargs):
        observations.append(1)
        return real_obs(*args, **kwargs)

    def targets(*args, **kwargs):
        actions.append(1)
        return real_targets(*args, **kwargs)

    monkeypatch.setattr(command, "assemble_observation", observe)
    monkeypatch.setattr(command, "joint_position_targets", targets)
    app = _to_walk()
    app.tick()
    assert observations
    assert actions


def _to_walk():
    app = make_app()
    app.boot()
    assert isinstance(app.policy, ZeroPolicy)
    app.submit(stand=True)
    loop = Loop(app, app.clock, app.period_s)
    loop.run(5)
    app.submit(walk=True)
    loop.run(1)
    assert app.state is State.WALK
    return app


def _stale_actuators(app) -> None:
    for bus in app.plant.buses.values():
        bus.stale_s = 0.08


class _NanPolicy:
    calls = 0

    def infer(self, observation):
        self.calls += 1
        return np.full(12, np.nan)


def _nan_policy(app) -> None:
    app.policy = _NanPolicy()
