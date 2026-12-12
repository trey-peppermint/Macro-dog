# SPDX-License-Identifier: Apache-2.0
"""SI manifest. Sim reads this instead of a MuJoCo file written by CAD."""

from __future__ import annotations

import json
from typing import Any

from macrodog_cad.kinematics import KNEE_RIGHT_HAND_AXIS, foot_from_hip
from macrodog_cad.model import RobotModel

SCHEMA_VERSION = "0.1.0"


def _num(value: float) -> float:
    return round(float(value), 8)


def _vec(values) -> list[float]:
    return [_num(item) for item in values]


def _inertia(matrix: list[list[float]]) -> dict[str, float]:
    return {
        "ixx": _num(matrix[0][0]),
        "iyy": _num(matrix[1][1]),
        "izz": _num(matrix[2][2]),
        "ixy": _num(matrix[0][1]),
        "ixz": _num(matrix[0][2]),
        "iyz": _num(matrix[1][2]),
    }


def build_manifest(model: RobotModel) -> dict[str, Any]:
    """Manifest in metres, kilograms, and radians. Shell mass is in the inertias."""

    robot = model.params
    pitch = robot.joint_spec("hip_pitch").default_rad
    knee = robot.joint_spec("knee").default_rad
    foot = foot_from_hip(pitch, knee, robot.thigh_m, robot.shank_m)
    links = []
    for link in model.links:
        links.append(
            {
                "name": link.name,
                "inertial": {
                    "source": "cad",
                    "mass_kg": _num(link.mass_kg),
                    "com_m": _vec(link.com_m),
                    "inertia_kg_m2": _inertia(link.inertia),
                },
                "mass_breakdown": [
                    {
                        "part": part.name,
                        "mass_kg": _num(part.mass_kg),
                        "material": part.material,
                        "process": part.process,
                        "source": part.source,
                        "cosmetic": part.cosmetic,
                        "load_bearing": part.load_bearing,
                    }
                    for part in link.parts
                ],
                "collision": _collision(robot, link.name),
            }
        )
    joints = []
    for joint in model.joints:
        record: dict[str, Any] = {
            "name": joint.name,
            "type": joint.joint_type,
            "parent": joint.parent,
            "child": joint.child,
            "origin_xyz_m": _vec(joint.origin_xyz_m),
            "policy": joint.policy,
        }
        if joint.joint_type == "revolute":
            if joint.policy:
                actuator = robot.actuator.part
            else:
                actuator = robot.head_joint_spec(joint.name).part
            record.update(
                {
                    "axis": _vec(joint.axis or ()),
                    "range_rad": [_num(joint.lower_rad or 0.0), _num(joint.upper_rad or 0.0)],
                    "default_rad": _num(joint.default_rad or 0.0),
                    "drive_ratio": _num(joint.drive_ratio or 1.0),
                    "actuator": actuator,
                    "can_bus": joint.can_bus,
                    "can_id": joint.can_id,
                }
            )
        joints.append(record)
    return {
        "schema_version": SCHEMA_VERSION,
        "name": robot.name,
        "parameter_sha256": robot.sha256,
        "parameter_path": "params/robot.toml",
        "root_link": robot.root_link,
        "variant": robot.spine,
        "spine_interface": robot.spine_interface,
        "units": {"length": "m", "mass": "kg", "inertia": "kg*m^2", "angle": "rad"},
        "frame": robot.frame,
        "frames": {
            "positive_hip_abduction": "right_hand_about_plus_x",
            "positive_hip_pitch": "thigh_rearward",
            "positive_knee": "flexion_backward",
            "knee_right_hand_axis": list(KNEE_RIGHT_HAND_AXIS),
            "knee_axis_note": (
                "params records the knee axis line as +y. Positive flexion_backward "
                "is a right-hand rotation about -y, so the standing pose "
                "(hip pitch = half the knee angle) puts the foot under the hip."
            ),
        },
        "policy_joints": list(model.policy_joint_names()),
        "outside_policy": list(robot.policy.outside_policy),
        "mass_kg": _num(model.mass_kg),
        "shell_mass_kg": _num(model.shell_mass_kg),
        "mass_cap_kg": _num(robot.mass_cap_kg),
        "standing_foot_in_hip_pitch_m": _vec(foot),
        "links": links,
        "joints": joints,
        "actuators": {
            "part": robot.actuator.part,
            "count": robot.actuator.count,
            "mass_kg": _num(robot.actuator.mass_kg),
            "peak_nm": _num(robot.actuator.peak_nm),
            "rated_nm": _num(robot.actuator.rated_nm),
            "knee_drive": robot.knee_drive,
            "knee_ratio": _num(robot.knee_ratio),
            "armature_kg_m2": None,
            "armature_note": "RS02 rotor inertia is not published and is not invented here.",
        },
        "interfaces": {
            "spine_flange": {
                "name": robot.spine_interface,
                "bolt": "M4",
                "pattern_yz_mm": [[-26, -18], [-26, 18], [26, -18], [26, 18]],
                "dowel_diameter_mm": 4.0,
                "tube_od_mm": 25.0,
                "tube_count": 2,
            },
            "hip_yaw": "bolt-on interface only; no yaw joint in v1",
            "ankle": "bolt-on flange under the ball foot; no ankle joint in v1",
            "bolt_on": [list(pair) for pair in robot.bolt_on],
        },
        "compute": robot.compute_board,
        "camera": {"vendor": robot.camera_vendor, "location": robot.camera_location},
        "export": {
            "meshes_committed": False,
            "stl_step": "macrodog-cad export writes STL and STEP on demand",
            "units_stl_default": "mm",
        },
    }


def _collision(robot, link: str) -> list[dict[str, Any]]:
    thigh = robot.thigh_m
    shank = robot.shank_m
    radius = robot.foot_diameter_m / 2.0
    if link == robot.root_link:
        return [
            {
                "type": "box",
                "size_m": [
                    _num(robot.hip_spacing_m + 0.16),
                    _num(robot.track_width_m + 0.08),
                    0.16,
                ],
                "origin_xyz_m": [_num(-robot.hip_spacing_m / 2.0), 0.0, 0.02],
            }
        ]
    if link in {"head_yaw_link", "head_pitch_link", "head_roll_link"}:
        return [{"type": "box", "size_m": [0.05, 0.03, 0.04], "origin_xyz_m": [0.0, 0.0, 0.0]}]
    if link == "head":
        return [{"type": "box", "size_m": [0.05, 0.09, 0.06], "origin_xyz_m": [0.12, 0.0, 0.0]}]
    if link == "jaw":
        # Beam and pad, authored in the hinge frame. The pad centre is at x = 80 mm.
        return [{"type": "box", "size_m": [0.088, 0.016, 0.008], "origin_xyz_m": [0.044, 0.0, 0.0]}]
    if link in {"ear_left", "ear_right"}:
        sign = 1.0 if link.endswith("left") else -1.0
        return [{"type": "box", "size_m": [0.028, 0.026, 0.056], "origin_xyz_m": [0.0, _num(sign * 0.011), 0.026]}]
    if link.endswith("_thigh"):
        return [
            {
                "type": "capsule",
                "radius_m": 0.03,
                "from_m": [0.0, 0.0, 0.0],
                "to_m": [0.0, 0.0, _num(-thigh)],
            }
        ]
    if link.endswith("_shank"):
        return [
            {
                "type": "capsule",
                "radius_m": 0.02,
                "from_m": [0.0, 0.0, 0.0],
                "to_m": [0.0, 0.0, _num(-shank + radius)],
            },
            {"type": "sphere", "radius_m": _num(radius), "center_m": [0.0, 0.0, _num(-shank)]},
        ]
    if link.endswith("_hip"):
        return [
            {
                "type": "box",
                "size_m": [0.08, _num(robot.abduction_offset_m + 0.04), 0.08],
                "origin_xyz_m": [0.0, _num(robot.abduction_offset_m / 2.0), 0.0],
            }
        ]
    return []


def manifest_json(model: RobotModel) -> str:
    return json.dumps(build_manifest(model), indent=2) + "\n"
