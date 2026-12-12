# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from macrodog_runtime.config import load_safety
from macrodog_runtime.policy.onnx_policy import expected_contract, load_policy

from macrodog_contract import (
    action_layout_for,
    joint_position_targets,
    load_robot,
    observation_layout_for,
)
from macrodog_sim.config import ACTION_CLIP, DEFAULT_NUM_ENVS, GAIT_PROBABILITY
from macrodog_sim.export_onnx import contract_record, export_actor
from macrodog_sim.observe import flat_observation
from macrodog_sim.paths import REPO_ROOT
from macrodog_sim.ppo import Actor


def test_observation_is_71_and_zero_action_is_home():
    robot = load_robot()
    layout = observation_layout_for(robot)
    action = action_layout_for(robot)
    assert layout.size == 71
    assert action.size == 12
    assert layout.terms[0].name == "base_ang_vel"
    assert layout.term("joint_pos").name == "joint_pos"
    assert layout.term("head_joint_pos").size == 6
    zeros = {
        "base_ang_vel": np.zeros(3),
        "projected_gravity": np.array([0.0, 0.0, -1.0]),
        "velocity_cmd": np.zeros(3),
        "pose_cmd": np.zeros(2),
        "gait_cmd": np.array([1.0, 0.0, 0.0, 0.0]),
        "gait_clock": np.zeros(2),
        "joint_pos": np.zeros(12),
        "joint_vel": np.zeros(12),
        "last_action": np.zeros(12),
        "head_joint_pos": np.zeros(6),
        "head_joint_vel": np.zeros(6),
        "head_joint_target": np.zeros(6),
    }
    flat = flat_observation(zeros, layout)
    assert flat.shape == (71,)
    home = joint_position_targets(
        np.zeros(12),
        default_rad=robot.default_position_rad,
        lower_rad=robot.lower_rad,
        upper_rad=robot.upper_rad,
        scale_rad=action.scale_rad,
        clip=ACTION_CLIP,
    )
    assert np.allclose(home, robot.default_position_rad)


def test_knee_offset_does_not_apply_the_ratio():
    robot = load_robot()
    action = np.zeros(12)
    knee = robot.joint_names.index("fl_knee")
    action[knee] = 1.0
    targets = joint_position_targets(
        action,
        default_rad=robot.default_position_rad,
        lower_rad=robot.lower_rad,
        upper_rad=robot.upper_rad,
        scale_rad=robot.policy.action_scale_rad,
        clip=ACTION_CLIP,
    )
    delta = targets[knee] - robot.default_position_rad[knee]
    assert delta == pytest.approx(robot.policy.action_scale_rad)
    assert abs(delta - robot.policy.action_scale_rad * robot.knee_ratio) > 1e-6
    assert abs(delta - robot.policy.action_scale_rad / robot.knee_ratio) > 1e-6


def test_onnx_matches_torch_and_bakes_normalization(tmp_path):
    robot = load_robot()
    layout = observation_layout_for(robot)
    actor = Actor(layout.size, action_layout_for(robot).size, (32, 32))
    actor.obs_mean.copy_(torch.linspace(-0.1, 0.1, layout.size))
    actor.obs_std.copy_(torch.linspace(0.5, 1.5, layout.size))
    onnx_path = tmp_path / "policy.onnx"
    golden = tmp_path / "golden.npz"
    export_actor(actor, onnx_path, golden)
    model = onnx.load(str(onnx_path))
    ops = {node.op_type for node in model.graph.node}
    assert "Sub" in ops and "Div" in ops
    raw = next(
        item.value for item in model.metadata_props if item.key == "macrodog_contract"
    )
    embedded = json.loads(raw)
    action = action_layout_for(robot)
    required = expected_contract(robot, layout, action)
    for key, want in required.items():
        assert embedded[key] == want
    assert embedded["params_sha256"] == robot.sha256
    assert embedded["outside_policy"] == list(robot.policy.outside_policy)
    assert embedded["normalization"] == "baked"
    assert embedded == contract_record(robot, layout)
    stored = np.load(golden)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        expected = actor(torch.as_tensor(stored["obs"])).numpy()
    got = session.run(None, {"obs": stored["obs"]})[0]
    assert np.allclose(got, expected, atol=1e-5)
    assert np.allclose(got, stored["action"], atol=1e-5)
    batch = torch.randn(4, layout.size)
    with torch.no_grad():
        batch_expected = actor(batch).numpy()
    batch_got = session.run(None, {"obs": batch.numpy().astype(np.float32)})[0]
    assert np.allclose(batch_got, batch_expected, atol=1e-5)
    safety = load_safety(REPO_ROOT / "runtime" / "config" / "safety.toml")
    loaded = load_policy(onnx_path, robot, layout, action, safety)
    assert loaded.infer(np.zeros(layout.size, np.float32)).shape == (action.size,)


def test_training_defaults_fit_16gb_and_skip_gallop():
    assert DEFAULT_NUM_ENVS == 2048
    assert GAIT_PROBABILITY["gallop"] == 0.0
    assert abs(sum(GAIT_PROBABILITY.values()) - 1.0) < 1e-9
