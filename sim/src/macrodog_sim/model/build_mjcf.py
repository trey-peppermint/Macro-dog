# SPDX-License-Identifier: Apache-2.0

"""Generate ``robot.xml`` and the scenes from the loaded description."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from macrodog_contract import RobotParams

from macrodog_sim.model.collision import exclude_pairs
from macrodog_sim.model.description import Body, Geom, RobotModel
from macrodog_sim.model.kinematics import foot_from_hip, stand_height
from macrodog_sim.model.loader import load_model
from macrodog_sim.paths import ROBOT_XML, SCENE_XML
from macrodog_sim.yaml_lite import loads

_LEG_ORDER = ("fl", "fr", "rl", "rr")


def contact_parameters() -> dict:
    from macrodog_sim.paths import CONTACT_YAML

    return loads(CONTACT_YAML.read_text(encoding="utf-8"))


def build_spec(robot: RobotParams, model: RobotModel, *, actuators: bool = True) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.modelname = "macro_dog"
    spec.compiler.degree = False
    spec.compiler.inertiafromgeom = False
    spec.compiler.boundmass = 0
    spec.compiler.boundinertia = 0
    _add_body(spec.worldbody, model.bodies["hip_front"], model)
    colliding = [name for name, body in model.bodies.items() if body.geoms]
    parent = {name: body.parent for name, body in model.bodies.items()}
    for name_a, name_b in exclude_pairs(colliding, parent):
        spec.add_exclude(bodyname1=name_a, bodyname2=name_b)
    if actuators:
        _add_actuators(spec, model, robot)
    _add_sensors(spec, robot, model)
    _add_keyframes(spec, robot)
    return spec


def _add_body(parent: mujoco.MjsBody, body: Body, model: RobotModel) -> None:
    spec_body = parent.add_body(name=body.name, pos=list(body.pos))
    spec_body.mass = body.inertial.mass
    spec_body.ipos = np.asarray(body.inertial.com, dtype=float)
    spec_body.explicitinertial = True
    products = body.inertial.inertia[3:]
    if sum(abs(value) for value in products) < 1e-12:
        spec_body.inertia = np.asarray(body.inertial.inertia[:3], dtype=float)
    else:
        spec_body.fullinertia = np.asarray(body.inertial.inertia, dtype=float)
    if body.name == "hip_front":
        spec_body.add_freejoint(name="root")
        spec_body.add_site(name="imu", pos=[0.0, 0.0, 0.0])
    if body.joint is not None:
        joint = spec_body.add_joint(
            name=body.joint.name,
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=list(body.joint.axis),
        )
        joint.limited = True
        joint.range = [body.joint.lower, body.joint.upper]
        joint.armature = body.joint.armature
        joint.frictionloss = body.joint.frictionloss
        joint.damping = np.array([body.joint.damping, 0.0, 0.0])
    for geom in body.geoms:
        _add_geom(spec_body, geom)
        if geom.role == "foot":
            spec_body.add_site(name=f"{geom.name}_site", pos=list(geom.pos))
    for child in _children(model, body.name):
        _add_body(spec_body, child, model)


def _children(model: RobotModel, parent: str) -> list[Body]:
    children = [body for body in model.bodies.values() if body.parent == parent]

    def key(body: Body) -> tuple:
        # Hinges are created in this walk. Legs go fl, fr, rl, rr so qpos
        # matches the contract. Fixed children (the head, and a baseline
        # bridge) come first and add no degrees of freedom. hip_rear, when
        # the baseline is in use, comes after the front legs.
        leg = body.name[:2]
        if body.name == "hip_rear":
            return (2, 0)
        if leg in _LEG_ORDER and (
            body.name.endswith("_hip") or body.name.endswith("_abad")
        ):
            return (1, _LEG_ORDER.index(leg))
        return (0, body.name)

    return sorted(children, key=key)


def _add_geom(spec_body: mujoco.MjsBody, geom: Geom) -> None:
    contact = contact_parameters()
    kwargs: dict = {
        "name": geom.name,
        "type": _GEOM_TYPE[geom.shape],
        "rgba": list(geom.rgba),
    }
    if geom.shape == "capsule" and geom.fromto is not None:
        kwargs["fromto"] = list(geom.fromto)
        kwargs["size"] = [geom.size[0], 0.0, 0.0]
    elif geom.shape == "sphere":
        kwargs["size"] = [geom.size[0], 0.0, 0.0]
        kwargs["pos"] = list(geom.pos)
    else:
        kwargs["size"] = list(geom.size)
        kwargs["pos"] = list(geom.pos)
    spec_geom = spec_body.add_geom(**kwargs)
    spec_geom.density = 0
    spec_geom.friction = np.asarray(contact["friction"], dtype=float)
    spec_geom.condim = int(contact["condim"])
    spec_geom.solref = np.asarray(contact["solref"], dtype=float)
    spec_geom.solimp = np.asarray(contact["solimp"], dtype=float)
    spec_geom.margin = 0.0
    if geom.role == "foot":
        spec_geom.priority = int(contact["foot_priority"])


_GEOM_TYPE = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
}


def _add_actuators(spec: mujoco.MjSpec, model: RobotModel, robot: RobotParams) -> None:
    joints = [body.joint for body in model.bodies.values() if body.joint is not None]
    legs = list(robot.joint_names)
    heads = list(robot.head_joint_names)

    def order(joint) -> tuple[int, int]:
        if joint.name in legs:
            return (0, legs.index(joint.name))
        return (1, heads.index(joint.name))

    for joint in sorted(joints, key=order):
        actuator = spec.add_actuator(
            name=joint.name,
            target=joint.name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
        )
        actuator.set_to_motor()
        actuator.gear[0] = 1.0
        actuator.forcelimited = True
        actuator.forcerange = [-joint.peak_nm, joint.peak_nm]
        actuator.ctrllimited = True
        actuator.ctrlrange = [-joint.peak_nm, joint.peak_nm]


def _add_sensors(spec: mujoco.MjSpec, robot: RobotParams, model: RobotModel) -> None:
    _sensor(spec, mujoco.mjtSensor.mjSENS_GYRO, "imu_gyro", mujoco.mjtObj.mjOBJ_SITE, "imu")
    _sensor(
        spec,
        mujoco.mjtSensor.mjSENS_ACCELEROMETER,
        "imu_acc",
        mujoco.mjtObj.mjOBJ_SITE,
        "imu",
    )
    _sensor(
        spec,
        mujoco.mjtSensor.mjSENS_FRAMEQUAT,
        "imu_quat",
        mujoco.mjtObj.mjOBJ_SITE,
        "imu",
    )
    for name in robot.joint_names:
        _sensor(
            spec,
            mujoco.mjtSensor.mjSENS_JOINTPOS,
            f"{name}_pos",
            mujoco.mjtObj.mjOBJ_JOINT,
            name,
        )
        _sensor(
            spec,
            mujoco.mjtSensor.mjSENS_JOINTVEL,
            f"{name}_vel",
            mujoco.mjtObj.mjOBJ_JOINT,
            name,
        )
        _sensor(
            spec,
            mujoco.mjtSensor.mjSENS_ACTUATORFRC,
            f"{name}_frc",
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            name,
        )
    for body in model.bodies.values():
        for geom in body.geoms:
            if geom.role not in {"foot", "structure"}:
                continue
            if geom.shape == "box" or geom.role == "foot" or "shank" in geom.name or "thigh" in geom.name:
                _sensor(
                    spec,
                    mujoco.mjtSensor.mjSENS_CONTACT,
                    f"{geom.name}_contact",
                    mujoco.mjtObj.mjOBJ_GEOM,
                    geom.name,
                    (2, 3, 1),
                )


def _sensor(spec, sensor_type, name, objtype, objname, intprm=None) -> None:
    sensor = spec.add_sensor()
    sensor.type = sensor_type
    sensor.name = name
    sensor.objtype = objtype
    sensor.objname = objname
    if intprm is not None:
        for index, value in enumerate(intprm):
            sensor.intprm[index] = value


def _add_keyframes(spec: mujoco.MjSpec, robot: RobotParams) -> None:
    # DFS visits the head chain before the legs, so head defaults lead qpos.
    head = [robot.head_joint_spec(name).default_rad for name in robot.head_joint_names]
    height = stand_height(robot)
    home = head + list(robot.default_position_rad)
    _key(spec, "home", height, (1.0, 0.0, 0.0, 0.0), home)
    crouch_legs = _pose(robot, hip_delta=0.35, knee_delta=0.45)
    crouch_height = _feet_on_ground(robot, crouch_legs)
    _key(spec, "crouch", crouch_height, (1.0, 0.0, 0.0, 0.0), head + crouch_legs)
    # On the hip modules: a half turn about x plus a nose-down pitch, with the
    # legs folded so the trunk boxes are the lowest primitives.
    lying_joints = head + _absolute_pose(robot, hip=0.2, knee=0.4)
    quat = _quat_roll_pitch(math.pi, -1.2)
    _key(spec, "lying", 0.20, quat, lying_joints)


def _absolute_pose(robot: RobotParams, *, hip: float, knee: float) -> list[float]:
    values: list[float] = []
    for name, lower, upper in zip(robot.joint_names, robot.lower_rad, robot.upper_rad, strict=True):
        suffix = name.split("_", 1)[1]
        if suffix == "hip_pitch":
            value = hip
        elif suffix == "knee":
            value = knee
        else:
            value = 0.0
        values.append(min(upper, max(lower, value)))
    return values


def _quat_roll_pitch(roll: float, pitch: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    return (cr * cp, sr * cp, cr * sp, sr * sp)


def _pose(robot: RobotParams, *, hip_delta: float, knee_delta: float) -> list[float]:
    values: list[float] = []
    for name, default, lower, upper in zip(
        robot.joint_names,
        robot.default_position_rad,
        robot.lower_rad,
        robot.upper_rad,
        strict=True,
    ):
        suffix = name.split("_", 1)[1]
        if suffix == "hip_pitch":
            value = default + hip_delta
        elif suffix == "knee":
            value = default + knee_delta
        else:
            value = default
        values.append(min(upper, max(lower, value)))
    return values


def _feet_on_ground(robot: RobotParams, joints: list[float]) -> float:
    hip = joints[robot.joint_names.index("fl_hip_pitch")]
    knee = joints[robot.joint_names.index("fl_knee")]
    foot = foot_from_hip(hip, knee, robot.thigh_m, robot.shank_m)
    return float(-foot[2] + robot.foot_diameter_m / 2.0)


def _key(spec, name, z, quat, joints) -> None:
    key = spec.add_key(name=name)
    key.qpos = np.array([0.0, 0.0, z, *quat, *joints], dtype=float)


def robot_xml(robot: RobotParams | None = None, model: RobotModel | None = None) -> str:
    if robot is None or model is None:
        robot, model = load_model()
    return build_spec(robot, model, actuators=True).to_xml()


def spec_without_actuators() -> mujoco.MjSpec:
    """Spec mjlab compiles. The DC-motor actuator adds its own motors."""

    robot, model = load_model()
    return build_spec(robot, model, actuators=False)


def write_model(directory: Path | None = None) -> None:
    robot, model = load_model()
    robot_text = robot_xml(robot, model)
    target = directory if directory is not None else ROBOT_XML.parent
    (target / "robot.xml").write_text(robot_text, encoding="utf-8")
    from macrodog_sim.model.scenes import write_scenes

    write_scenes(target)


def check_model() -> list[str]:
    robot, model = load_model()
    expected = {
        ROBOT_XML: robot_xml(robot, model),
    }
    from macrodog_sim.model.scenes import scene_texts

    expected.update(scene_texts())
    drift: list[str] = []
    for path, text in expected.items():
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            drift.append(str(path))
    return drift


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Macro Dog MJCF.")
    parser.add_argument("--check", action="store_true", help="Fail if generated files differ.")
    parser.add_argument("--write", action="store_true", help="Write robot.xml and the scenes.")
    args = parser.parse_args(argv)
    if args.check:
        drift = check_model()
        if drift:
            print("MJCF drift:\n" + "\n".join(drift))
            return 1
        print("MJCF matches the generator.")
        return 0
    write_model()
    print(f"Wrote {ROBOT_XML} and {SCENE_XML}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
