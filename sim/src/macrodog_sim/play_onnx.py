# SPDX-License-Identifier: Apache-2.0

"""Play an ONNX policy in CPU MuJoCo. No PyTorch and no viewer."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort

from macrodog_contract import joint_position_targets

from macrodog_sim.config import ACTION_CLIP
from macrodog_sim.env import CpuEnv


def play(
    policy_path: Path,
    *,
    steps: int = 200,
    scene: Path | None = None,
    seed: int = 0,
) -> dict[str, float]:
    session = ort.InferenceSession(str(policy_path), providers=["CPUExecutionProvider"])
    env = CpuEnv(1, seed=seed, randomize=False, scene=scene)
    obs = env.reset()
    height = []
    for _ in range(steps):
        action = session.run(None, {"obs": obs.astype(np.float32)})[0]
        obs, _reward, _terminated, _truncated, info = env.step(action)
        decoded = np.asarray(
            joint_position_targets(
                np.clip(action.reshape(-1), -ACTION_CLIP, ACTION_CLIP),
                default_rad=env.robot.default_position_rad,
                lower_rad=env.robot.lower_rad,
                upper_rad=env.robot.upper_rad,
                scale_rad=env.actions.scale_rad,
                clip=ACTION_CLIP,
            )
        )
        if not np.allclose(decoded, info["position_target"][0]):
            raise RuntimeError("playback targets drifted from joint_position_targets")
        height.append(float(env.data[0].qpos[2]))
        if not np.isfinite(obs).all():
            raise RuntimeError("non-finite observation during playback")
    return {
        "steps": float(steps),
        "height_end": height[-1],
        "finite": 1.0,
        "action_dim": float(info["position_target"].shape[-1]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Play an ONNX locomotion policy.")
    parser.add_argument("policy", type=Path)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--scene", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    result = play(args.policy, steps=args.steps, scene=args.scene, seed=args.seed)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
