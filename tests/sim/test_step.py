# SPDX-License-Identifier: Apache-2.0

import mujoco
import numpy as np

from macrodog_sim.model.kinematics import stand_height
from macrodog_sim.model.loader import load_model
from macrodog_sim.paths import SCENE_XML
from macrodog_sim.physics import dc_motor_clip, impedance_torque


def _hold(seconds: float, target_offset: np.ndarray | None = None):
    robot, description = load_model()
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    joint_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in robot.joint_names
    ]
    qadr = np.array([model.jnt_qposadr[index] for index in joint_ids])
    vadr = np.array([model.jnt_dofadr[index] for index in joint_ids])
    kp = np.zeros(12)
    kd = np.zeros(12)
    peak = np.zeros(12)
    speed = np.zeros(12)
    for index, name in enumerate(robot.joint_names):
        for body in description.bodies.values():
            if body.joint is not None and body.joint.name == name:
                kp[index] = body.joint.kp
                kd[index] = body.joint.kd
                peak[index] = body.joint.peak_nm
                speed[index] = body.joint.speed
    target = np.array(robot.default_position_rad)
    if target_offset is not None:
        target = target + target_offset
    leg_act = np.array(
        [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in robot.joint_names
        ]
    )
    head_act = np.array(
        [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in robot.head_joint_names
        ]
    )
    hq = np.array(
        [
            model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
            for name in robot.head_joint_names
        ]
    )
    hv = np.array(
        [
            model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
            for name in robot.head_joint_names
        ]
    )
    hkp = np.zeros(len(robot.head_joint_names))
    hkd = np.zeros(len(robot.head_joint_names))
    hpeak = np.zeros(len(robot.head_joint_names))
    hspeed = np.zeros(len(robot.head_joint_names))
    for index, name in enumerate(robot.head_joint_names):
        for body in description.bodies.values():
            if body.joint is not None and body.joint.name == name:
                hkp[index] = body.joint.kp
                hkd[index] = body.joint.kd
                hpeak[index] = body.joint.peak_nm
                hspeed[index] = body.joint.speed
    htarget = np.array(
        [robot.head_joint_spec(name).default_rad for name in robot.head_joint_names]
    )
    before = sum(
        int(data.warning[index].number) for index in range(mujoco.mjtWarning.mjNWARNING)
    )
    steps = int(round(seconds / model.opt.timestep))
    min_dist = 0.0
    for _ in range(steps):
        tau = impedance_torque(
            data.qpos[qadr], data.qvel[vadr], target, kp, kd, peak, speed
        )
        allowed = dc_motor_clip(np.full(12, 1e6), data.qvel[vadr], peak, speed, peak)
        allowed_neg = dc_motor_clip(
            np.full(12, -1e6), data.qvel[vadr], peak, speed, peak
        )
        assert np.all(tau <= allowed + 1e-6)
        assert np.all(tau >= allowed_neg - 1e-6)
        data.ctrl[leg_act] = tau
        data.ctrl[head_act] = impedance_torque(
            data.qpos[hq], data.qvel[hv], htarget, hkp, hkd, hpeak, hspeed
        )
        mujoco.mj_step(model, data)
        assert np.isfinite(data.qpos).all()
        if data.ncon:
            min_dist = min(
                min_dist, float(min(data.contact[i].dist for i in range(data.ncon)))
            )
    after = sum(
        int(data.warning[index].number) for index in range(mujoco.mjtWarning.mjNWARNING)
    )
    return data, before, after, min_dist, robot


def test_home_hold_is_stable():
    data, before, after, min_dist, robot = _hold(5.0)
    height = stand_height(robot)
    assert abs(data.qpos[2] - height) / height < 0.05
    assert min_dist > -0.002
    assert after == before


def test_step_response_respects_torque_speed_curve():
    offset = np.zeros(12)
    offset[1] = 0.2
    data, before, after, _min_dist, _robot = _hold(0.4, offset)
    assert np.isfinite(data.qpos).all()
    assert after == before
