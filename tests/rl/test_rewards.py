# SPDX-License-Identifier: Apache-2.0

import numpy as np

from macrodog_contract import load_robot
from macrodog_sim.commands import GaitCommand, desired_stance
from macrodog_sim.config import TILT_LIMIT_RAD
from macrodog_sim.rewards import (
    WEIGHTS,
    RewardInputs,
    fallen,
    reward_terms,
    total_reward,
)


def _state(**overrides) -> RewardInputs:
    robot = load_robot()
    base = dict(
        lin_vel_xy=np.zeros(2),
        yaw_rate=0.0,
        vel_cmd=np.zeros(3),
        height=0.30,
        height_target=0.30,
        pitch=0.0,
        pitch_cmd=0.0,
        projected_gravity=np.array([0.0, 0.0, -1.0]),
        ang_vel=np.zeros(3),
        vz=0.0,
        action=np.zeros(12),
        last_action=np.zeros(12),
        joint_acc=np.zeros(12),
        torque=np.zeros(12),
        joint_vel=np.zeros(12),
        rated=np.full(12, 6.0),
        foot_contact=np.ones(4, dtype=bool),
        foot_speed=np.zeros(4),
        desired_stance=np.ones(4, dtype=bool),
        air_time=np.zeros(4),
        nonfoot_contact=False,
        self_collision=False,
        q=np.array(robot.default_position_rad),
        q_default=np.array(robot.default_position_rad),
        lower=np.array(robot.lower_rad),
        upper=np.array(robot.upper_rad),
        abduction_index=np.array([0, 3, 6, 9]),
        zero_command=True,
        terminated=False,
    )
    base.update(overrides)
    return RewardInputs(**base)


def test_each_term_on_a_hand_built_state():
    terms = reward_terms(_state())
    assert set(terms) == set(WEIGHTS)
    assert terms["linear_velocity"] == 1.0
    assert terms["yaw_rate"] == 1.0
    assert terms["gait_schedule"] == 1.0
    assert terms["air_time"] == 0.0
    assert terms["pose"] == 1.0
    assert terms["vertical_velocity"] == 0.0
    assert terms["roll_pitch_rate"] == 0.0
    assert terms["tilt"] == 0.0
    assert terms["action_rate"] == 0.0
    assert terms["joint_acc"] == 0.0
    assert terms["power"] == 0.0
    assert terms["torque_above_rated"] == 0.0
    assert terms["slip"] == 0.0
    assert terms["bad_contact"] == 0.0
    assert terms["joint_limit"] == 0.0
    assert terms["home_deviation"] == 0.0
    assert terms["abduction"] == 0.0
    assert terms["termination"] == 0.0
    total, _ = total_reward(_state(terminated=True))
    # Every other term is at its stand value, so the extra is the termination weight.
    stand, _ = total_reward(_state())
    assert total - stand == WEIGHTS["termination"]
    assert WEIGHTS["termination"] == -200.0


def test_termination_fires_when_the_trunk_is_flipped():
    assert not fallen(np.array([0.0, 0.0, -1.0]), limit=TILT_LIMIT_RAD)
    assert fallen(np.array([0.0, 0.0, 1.0]), limit=TILT_LIMIT_RAD)


def test_gallop_is_not_sampled_and_trot_has_a_clock():
    rng = np.random.default_rng(1)
    command = GaitCommand(rng)
    seen = {command.resample() for _ in range(300)}
    assert "gallop" not in seen
    assert "walk" in seen and "trot" in seen
    command.gait = "stand"
    command.phase = 0.4
    assert np.allclose(command.clock, 0.0)
    command.gait = "trot"
    command.phase = 0.25
    assert not np.allclose(command.clock, 0.0)
    stance = desired_stance("trot", 0.0)
    assert stance.tolist() == [True, False, False, True]
