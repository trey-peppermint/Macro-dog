# SPDX-License-Identifier: Apache-2.0

"""ONNX contract refusal, logging, and MuJoCo sim mode."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from macrodog_contract import load_robot

from macrodog_runtime.app import ControlApp
from macrodog_runtime.control.state_machine import State
from macrodog_runtime.loop import Loop
from macrodog_runtime.policy.onnx_policy import (
    PolicyRejected,
    expected_contract,
    load_policy,
)
from macrodog_runtime.telemetry.schema import pack_tick, unpack_tick
from macrodog_runtime.tools.jitter_bench import evaluate_jitter
from macrodog_runtime.tools.replay import replay

from conftest import make_app


def test_tick_record_roundtrip() -> None:
    observation = np.arange(53, dtype=np.float32)
    action = np.arange(12, dtype=np.float32)
    position = np.ones(12, dtype=np.float32)
    blob = pack_tick(
        sequence=3,
        time_ns=20,
        state=4,
        enabled=True,
        observation=observation,
        action=action,
        position=position,
        velocity=np.zeros(12),
        torque=np.zeros(12),
        command_position=position,
        gyro=np.zeros(3),
        gravity=np.array([0.0, 0.0, -1.0]),
        voltage=44.4,
        current=1.5,
    )
    record = unpack_tick(blob, 53, 12)
    assert record["sequence"] == 3
    assert np.allclose(record["observation"], observation)
    assert record["voltage"] == pytest.approx(44.4)
    assert record["estop_latched"] is False
    latched = pack_tick(
        sequence=4,
        time_ns=21,
        state=4,
        enabled=False,
        observation=observation,
        action=action,
        position=position,
        velocity=np.zeros(12),
        torque=np.zeros(12),
        command_position=position,
        gyro=np.zeros(3),
        gravity=np.array([0.0, 0.0, -1.0]),
        voltage=44.4,
        current=1.5,
        estop_latched=True,
    )
    assert unpack_tick(latched, 53, 12)["estop_latched"] is True


def test_matching_policy_loads_and_a_mismatch_is_refused(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    app = make_app()
    contract = expected_contract(app.robot, app.observation_layout, app.action_layout)
    path = tmp_path / "policy.onnx"
    _write_policy(path, contract)
    loaded = load_policy(
        path, app.robot, app.observation_layout, app.action_layout, app.safety
    )
    assert loaded.infer(np.zeros(app.observation_layout.size, np.float32)).shape == (
        12,
    )

    swapped = dict(contract)
    names = list(swapped["joint_names"])
    names[0], names[1] = names[1], names[0]
    swapped["joint_names"] = names
    bad = tmp_path / "swapped.onnx"
    _write_policy(bad, swapped)
    with pytest.raises(PolicyRejected):
        load_policy(
            bad, app.robot, app.observation_layout, app.action_layout, app.safety
        )

    missing = tmp_path / "bare.onnx"
    _write_policy(missing, None)
    with pytest.raises(PolicyRejected):
        load_policy(
            missing, app.robot, app.observation_layout, app.action_layout, app.safety
        )

    shaped = tmp_path / "shape.onnx"
    _write_policy(shaped, contract, obs_size=52)
    with pytest.raises(PolicyRejected):
        load_policy(
            shaped, app.robot, app.observation_layout, app.action_layout, app.safety
        )

    stale = dict(contract)
    stale["params_sha256"] = "0" * 64
    stale_path = tmp_path / "stale.onnx"
    _write_policy(stale_path, stale)
    with pytest.raises(PolicyRejected):
        load_policy(
            stale_path, app.robot, app.observation_layout, app.action_layout, app.safety
        )


def test_golden_mismatch_is_refused(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    app = make_app()
    contract = expected_contract(app.robot, app.observation_layout, app.action_layout)
    path = tmp_path / "policy.onnx"
    _write_policy(path, contract)
    np.savez(
        path.with_name("golden.npz"),
        observation=np.zeros((1, 53), np.float32),
        action=np.ones(12, np.float32),
    )
    with pytest.raises(PolicyRejected):
        load_policy(
            path, app.robot, app.observation_layout, app.action_layout, app.safety
        )


def test_log_replay_and_jitter_gate(tmp_path: Path) -> None:
    log_path = tmp_path / "ticks.mcap"
    app = make_app(log_path=log_path)
    app.boot()
    Loop(app, app.clock, app.period_s).run(5)
    app.close()
    assert replay(log_path, app.robot, app.observation_layout) == []
    report = evaluate_jitter([0.0] * 50)
    assert report.passed
    assert not evaluate_jitter([0.0, 0.01]).passed


def test_cli_mock_run_and_doctor() -> None:
    from macrodog_runtime.cli import main

    assert main(["doctor", "--mode", "mock"]) == 0
    assert main(["run", "--mode", "mock", "--ticks", "3"]) == 0
    assert main(["bus-scan", "--mode", "mock"]) == 0
    assert main(["jitter-bench", "--mode", "mock", "--ticks", "20"]) == 0


def test_sim_mode_needs_a_model(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ControlApp(mode="sim", model_path=tmp_path / "missing.xml")


def test_sim_stand_tilt_and_estop(tmp_path: Path) -> None:
    mujoco = pytest.importorskip("mujoco")
    del mujoco
    model = tmp_path / "robot.xml"
    model.write_text(_mjcf(), encoding="utf-8")
    app = ControlApp(mode="sim", model_path=model)
    assert app.boot() is State.IDLE
    assert app.last_command.enabled is False
    app.submit(stand=True)
    Loop(app, app.clock, app.period_s).run(10)
    assert app.state is State.STAND
    assert app.sim is not None
    app.sim.data.qpos[3:7] = _roll_quat(math.radians(70))
    app.tick()
    assert app.state is State.RECOVER
    app.submit(estop=True)
    app.tick()
    assert app.state is State.ESTOP
    assert app.last_command.enabled is False
    assert np.all(np.abs(app.sim.data.qfrc_applied) < 1e-8)


def test_sources_stay_permissive() -> None:
    import ast

    root = Path(__file__).resolve().parents[2] / "runtime" / "src"
    banned = {"can", "pygame", "hypothesis", "spidev", "python_can"}
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert text.startswith("# SPDX-License-Identifier: Apache-2.0"), path
        tree = ast.parse(text)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert imported.isdisjoint(banned), path


def _write_policy(
    path: Path, contract: dict | None, *, obs_size: int = 71, action_size: int = 12
) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    inputs = helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs_size])
    outputs = helper.make_tensor_value_info(
        "action", TensorProto.FLOAT, [1, action_size]
    )
    weight = numpy_helper.from_array(np.zeros((obs_size, action_size), np.float32), "W")
    node = helper.make_node("MatMul", ["obs", "W"], ["action"])
    graph = helper.make_graph([node], "policy", [inputs], [outputs], [weight])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    if contract is not None:
        entry = model.metadata_props.add()
        entry.key = "macrodog_contract"
        entry.value = json.dumps(contract)
    onnx.save(model, path)


def _mjcf() -> str:
    robot = load_robot()
    limbs = []
    for name in robot.joint_names:
        limbs.append(
            f"""<body name="{name}_link">
        <joint name="{name}" type="hinge" axis="0 1 0" range="-2.5 2.8" damping="1"/>
        <geom type="sphere" size="0.02" mass="0.05"/>
      </body>"""
        )
    body = "\n      ".join(limbs)
    return f"""
<mujoco model="macrodog-runtime-fixture">
  <option timestep="0.005" gravity="0 0 0"/>
  <worldbody>
    <body name="trunk" pos="0 0 0.3">
      <freejoint name="root"/>
      <geom type="box" size="0.2 0.08 0.04" mass="4"/>
      {body}
    </body>
  </worldbody>
</mujoco>
"""


def _roll_quat(roll: float) -> np.ndarray:
    half = 0.5 * roll
    return np.array([math.cos(half), math.sin(half), 0.0, 0.0])
