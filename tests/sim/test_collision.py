# SPDX-License-Identifier: Apache-2.0

import mujoco
import numpy as np

from macrodog_contract import load_robot
from macrodog_sim.model.collision import WELDED, is_excluded
from macrodog_sim.model.loader import load_model
from macrodog_sim.paths import SCENE_XML
from macrodog_sim.physics import impedance_torque


def _addresses(model, names):
    joint_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in names
    ]
    qadr = np.array([model.jnt_qposadr[index] for index in joint_ids])
    vadr = np.array([model.jnt_dofadr[index] for index in joint_ids])
    return qadr, vadr


def _gains(description, names):
    kp = np.zeros(len(names))
    kd = np.zeros(len(names))
    peak = np.zeros(len(names))
    speed = np.zeros(len(names))
    for index, name in enumerate(names):
        for body in description.bodies.values():
            if body.joint is not None and body.joint.name == name:
                kp[index] = body.joint.kp
                kd[index] = body.joint.kd
                peak[index] = body.joint.peak_nm
                speed[index] = body.joint.speed
    return kp, kd, peak, speed


def _holds(model, description, robot):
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
    hq, hv = _addresses(model, robot.head_joint_names)
    hkp, hkd, hpeak, hspeed = _gains(description, robot.head_joint_names)
    htarget = np.array(
        [robot.head_joint_spec(name).default_rad for name in robot.head_joint_names]
    )
    return leg_act, head_act, hq, hv, hkp, hkd, hpeak, hspeed, htarget


def _floor_geoms(model, data):
    names = set()
    for index in range(data.ncon):
        geom1 = model.geom(data.contact[index].geom1).name
        geom2 = model.geom(data.contact[index].geom2).name
        if "floor" in (geom1, geom2):
            names.add(geom2 if geom1 == "floor" else geom1)
    return names


def test_home_contacts_are_the_four_feet():
    robot = load_robot()
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(
        model, data, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    )
    _, description = load_model()
    qadr, vadr = _addresses(model, robot.joint_names)
    kp, kd, peak, speed = _gains(description, robot.joint_names)
    target = np.array(robot.default_position_rad)
    leg_act, head_act, hq, hv, hkp, hkd, hpeak, hspeed, htarget = _holds(
        model, description, robot
    )
    for _ in range(200):
        data.ctrl[leg_act] = impedance_torque(
            data.qpos[qadr], data.qvel[vadr], target, kp, kd, peak, speed
        )
        data.ctrl[head_act] = impedance_torque(
            data.qpos[hq], data.qvel[hv], htarget, hkp, hkd, hpeak, hspeed
        )
        mujoco.mj_step(model, data)
    touching = _floor_geoms(model, data)
    assert touching == {"fl_foot", "fr_foot", "rl_foot", "rr_foot"}


def test_lying_body_contacts_the_ground():
    robot, description = load_model()
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(
        model, data, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "lying")
    )
    qadr, vadr = _addresses(model, robot.joint_names)
    kp, kd, peak, speed = _gains(description, robot.joint_names)
    target = data.qpos[qadr].copy()
    leg_act, head_act, hq, hv, hkp, hkd, hpeak, hspeed, htarget = _holds(
        model, description, robot
    )
    for _ in range(300):
        data.ctrl[leg_act] = impedance_torque(
            data.qpos[qadr], data.qvel[vadr], target, kp, kd, peak, speed
        )
        data.ctrl[head_act] = impedance_torque(
            data.qpos[hq], data.qvel[hv], htarget, hkp, hkd, hpeak, hspeed
        )
        mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all()
    touching = _floor_geoms(model, data)
    trunk = {
        geom.name
        for body in description.bodies.values()
        if body.name in WELDED
        for geom in body.geoms
    }
    assert touching & trunk


def test_joint_sweep_skips_excluded_pairs():
    robot, description = load_model()
    parent = {name: body.parent for name, body in description.bodies.items()}
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)
    qadr, _vadr = _addresses(model, robot.joint_names)
    home = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    for joint_index, name in enumerate(robot.joint_names):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        lower, upper = model.jnt_range[jid]
        for value in np.linspace(lower, upper, 5):
            mujoco.mj_resetDataKeyframe(model, data, home)
            data.qpos[2] = 2.0
            data.qpos[qadr[joint_index]] = value
            mujoco.mj_forward(model, data)
            for contact_index in range(data.ncon):
                body1 = model.body(
                    model.geom_bodyid[data.contact[contact_index].geom1]
                ).name
                body2 = model.body(
                    model.geom_bodyid[data.contact[contact_index].geom2]
                ).name
                if body1 == "world" or body2 == "world":
                    continue
                assert not is_excluded(body1, body2, parent)
