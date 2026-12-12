# SPDX-License-Identifier: Apache-2.0

import numpy as np

from macrodog_contract import load_robot, observation_layout_for
from macrodog_sim.config import FOOT_FRICTION_RANGE, TRUNK_MASS_SCALE
from macrodog_sim.env import CpuEnv
from macrodog_sim.randomization import in_range, ranges_for, sample_draw


def test_zero_action_holds_the_home_targets():
    env = CpuEnv(1, seed=0, randomize=False)
    obs = env.reset()
    layout = observation_layout_for(load_robot())
    last = layout.term("last_action")
    assert obs.shape == (1, layout.size)
    assert np.isfinite(obs).all()
    assert np.allclose(obs[0, last.start : last.stop], 0.0)
    _obs, reward, terminated, _truncated, info = env.step(np.zeros((1, 12)))
    robot = load_robot()
    assert np.allclose(info["position_target"][0], robot.default_position_rad)
    assert np.isfinite(reward).all()
    assert not terminated[0]


def test_randomization_samples_stay_in_range():
    robot = load_robot()
    spec = ranges_for(robot)
    rng = np.random.default_rng(2)
    for _ in range(50):
        draw = sample_draw(robot, rng)
        assert in_range(draw["trunk_mass_scale"], TRUNK_MASS_SCALE)
        assert in_range(draw["foot_friction"], FOOT_FRICTION_RANGE)
        assert in_range(draw["motor_strength"], spec.motor_strength)
        assert in_range(draw["kp_kd_scale"], spec.kp_kd_scale)
        assert in_range(
            draw["voltage_scale"],
            (
                robot.battery.min_v / robot.battery.nominal_v,
                robot.battery.max_v / robot.battery.nominal_v,
            ),
        )
        assert np.all(np.abs(draw["encoder_bias"]) <= 0.03 + 1e-9)
        assert spec.trunk_mass_alpha[0] < 0 < spec.trunk_mass_alpha[1]


def test_random_actions_stay_finite():
    env = CpuEnv(16, seed=3, randomize=True)
    rng = np.random.default_rng(3)
    obs = env.reset()
    for _ in range(1000):
        action = rng.uniform(-1.0, 1.0, size=(16, 12))
        obs, reward, _terminated, _truncated, _info = env.step(action)
        assert np.isfinite(obs).all()
        assert np.isfinite(reward).all()
