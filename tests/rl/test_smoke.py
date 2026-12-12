# SPDX-License-Identifier: Apache-2.0

import numpy as np

from macrodog_sim.config import (
    SMOKE_HIDDEN_DIMS,
    SMOKE_ITERATIONS,
    SMOKE_NUM_ENVS,
    SMOKE_STEPS_PER_ENV,
)
from macrodog_sim.env import CpuEnv
from macrodog_sim.play_onnx import play
from macrodog_sim.ppo import smoke_train


def test_smoke_train_writes_checkpoint_and_onnx(tmp_path):
    env = CpuEnv(SMOKE_NUM_ENVS, seed=0, randomize=False)
    result = smoke_train(
        env,
        iterations=SMOKE_ITERATIONS,
        steps_per_env=SMOKE_STEPS_PER_ENV,
        hidden=SMOKE_HIDDEN_DIMS,
        out_dir=tmp_path,
    )
    assert np.isfinite(result["loss_last"])
    assert (tmp_path / "smoke.pt").is_file()
    assert (tmp_path / "smoke.onnx").is_file()
    report = play(tmp_path / "smoke.onnx", steps=200, seed=0)
    assert report["finite"] == 1.0
    assert report["steps"] == 200.0
