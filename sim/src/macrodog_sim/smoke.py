# SPDX-License-Identifier: Apache-2.0

"""CPU smoke train: a few PPO iterations, a checkpoint, and an ONNX file."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from macrodog_sim.config import SMOKE_HIDDEN_DIMS, SMOKE_ITERATIONS, SMOKE_NUM_ENVS, SMOKE_STEPS_PER_ENV
from macrodog_sim.env import CpuEnv
from macrodog_sim.ppo import smoke_train


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPU smoke train.")
    parser.add_argument("--out", type=Path, default=Path("logs/smoke"))
    parser.add_argument("--envs", type=int, default=SMOKE_NUM_ENVS)
    parser.add_argument("--iterations", type=int, default=SMOKE_ITERATIONS)
    args = parser.parse_args(argv)
    env = CpuEnv(args.envs, seed=0, randomize=False)
    result = smoke_train(
        env,
        iterations=args.iterations,
        steps_per_env=SMOKE_STEPS_PER_ENV,
        hidden=SMOKE_HIDDEN_DIMS,
        out_dir=args.out,
    )
    if not np.isfinite(result["loss_last"]):
        raise SystemExit("smoke loss was not finite")
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
