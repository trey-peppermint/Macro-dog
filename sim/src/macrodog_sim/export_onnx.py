# SPDX-License-Identifier: Apache-2.0

"""Export an actor with observation normalization baked into the graph."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import torch

from macrodog_contract import action_layout_for, load_robot, observation_layout_for

from macrodog_sim.actuators import load_actuators
from macrodog_sim.config import ACTION_CLIP, CONTROL_PERIOD_S, GAIT_HZ
from macrodog_sim.ppo import Actor
from macrodog_sim.rewards import SIGMA_HEIGHT, SIGMA_LIN, SIGMA_PITCH, SIGMA_YAW


def export_actor(actor: Actor, onnx_path: Path, golden_path: Path | None = None) -> None:
    actor.eval()
    robot = load_robot()
    layout = observation_layout_for(robot)
    dummy = torch.zeros(1, layout.size, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        actor,
        dummy,
        str(onnx_path),
        input_names=["obs"],
        output_names=["action"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
    )
    model = onnx.load(str(onnx_path))
    for key, value in metadata(robot, layout).items():
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value
    onnx.save(model, str(onnx_path))
    if golden_path is not None:
        _write_golden(actor, golden_path, layout.size)


def contract_record(robot, layout) -> dict:
    """The object stored under the ``macrodog_contract`` ONNX metadata key.

    The required fields match ``macrodog_runtime.policy.onnx_policy.expected_contract``.
    Gains and the gait table are optional fields that loader accepts.
    """

    action = action_layout_for(robot)
    actuators = load_actuators()
    suffixes = [name.split("_", 1)[1] for name in robot.joint_names]
    return {
        "layout_version": layout.version,
        "control_hz": robot.policy.control_hz,
        "joint_names": list(robot.joint_names),
        "head_joint_names": list(robot.head_joint_names),
        "obs_terms": [{"name": term.name, "size": term.size} for term in layout.terms],
        "obs_size": layout.size,
        "action_size": action.size,
        "action": robot.policy.action,
        "action_scale_rad": action.scale_rad,
        "params_sha256": robot.sha256,
        "outside_policy": list(robot.policy.outside_policy),
        "action_clip": ACTION_CLIP,
        "q_default": list(robot.default_position_rad),
        "lower_rad": list(robot.lower_rad),
        "upper_rad": list(robot.upper_rad),
        "kp": [actuators.kp[suffix] for suffix in suffixes],
        "kd": [actuators.kd[suffix] for suffix in suffixes],
        "f_gait": dict(GAIT_HZ),
        "control_period_s": CONTROL_PERIOD_S,
        "policy_kind": "locomotion",
        "normalization": "baked",
        "sigmas": {
            "linear_velocity": SIGMA_LIN,
            "yaw": SIGMA_YAW,
            "height": SIGMA_HEIGHT,
            "pitch": SIGMA_PITCH,
        },
    }


def metadata(robot, layout) -> dict[str, str]:
    return {"macrodog_contract": json.dumps(contract_record(robot, layout))}


def _write_golden(actor: Actor, path: Path, obs_dim: int) -> None:
    """One observation row. The runtime refuses a golden file that does not match."""

    generator = torch.Generator().manual_seed(0)
    obs = torch.randn(1, obs_dim, generator=generator, dtype=torch.float32)
    with torch.no_grad():
        action = actor(obs)
    row = obs.numpy().astype(np.float32)
    np.savez(
        path,
        observation=row,
        action=action.numpy().astype(np.float32).reshape(-1),
        obs=row,
    )


def main() -> None:
    robot = load_robot()
    layout = observation_layout_for(robot)
    actor = Actor(layout.size, len(robot.joint_names), (64, 64))
    out = Path("policies")
    export_actor(actor, out / "untrained.onnx", out / "golden.npz")
    print(f"Wrote {out / 'untrained.onnx'}")
