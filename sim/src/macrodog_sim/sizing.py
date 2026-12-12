# SPDX-License-Identifier: Apache-2.0

"""Torque report for a held stand. This is not a trot sizing run."""

from __future__ import annotations

import json

import numpy as np

from macrodog_sim.env import CpuEnv


def stand_report(*, seconds: float = 2.0) -> dict:
    env = CpuEnv(1, randomize=False)
    env.reset()
    action = np.zeros((1, env.actions.size))
    steps = int(round(seconds / 0.02))
    peak = np.zeros(env.actions.size)
    for _ in range(steps):
        env.step(action)
        peak = np.maximum(peak, np.abs(env.data[0].actuator_force[env.leg_act]))
    return {
        "seconds": seconds,
        "height_m": float(env.data[0].qpos[2]),
        "peak_torque_nm": {
            name: float(value) for name, value in zip(env.robot.joint_names, peak, strict=True)
        },
        "finite": bool(np.isfinite(peak).all()),
    }


def main() -> int:
    print(json.dumps(stand_report(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
