# SPDX-License-Identifier: Apache-2.0
"""Build, mass, inertia, frames, and printer-bed checks."""

from __future__ import annotations

import math

from macrodog_cad.checks import problems
from macrodog_cad.kernel import mesh_watertight, positive_definite, triangle_inequality
from macrodog_cad.kinematics import KNEE_RIGHT_HAND_AXIS, foot_from_hip

JOINT_ORDER = (
    "fl_hip_abduction",
    "fl_hip_pitch",
    "fl_knee",
    "fr_hip_abduction",
    "fr_hip_pitch",
    "fr_knee",
    "rl_hip_abduction",
    "rl_hip_pitch",
    "rl_knee",
    "rr_hip_abduction",
    "rr_hip_pitch",
    "rr_knee",
)


def test_checks_pass(model):
    from macrodog_cad.audit import measure

    assert problems(model) == []
    gaps = measure(model)
    assert 0.15 <= gaps["neck_to_yaw_ring_mm"] <= 0.40
    assert 0.15 <= gaps["neck_to_pelvis_left_mm"] <= 0.45
    assert 0.15 <= gaps["neck_to_pelvis_right_mm"] <= 0.45
    assert gaps["visor_flange_overlap_mm3"] >= 150.0


def test_policy_joints_and_head(model):
    assert model.policy_joint_names() == JOINT_ORDER
    assert model.policy_joint_names() == model.params.joint_names
    head = next(joint for joint in model.joints if joint.name == "head_mount")
    assert head.joint_type == "fixed"
    assert head.policy is False
    assert head.child == "head_yaw_link"
    head_names = tuple(
        joint.name
        for joint in model.joints
        if not joint.policy and joint.joint_type == "revolute"
    )
    assert head_names == model.params.head_joint_names
    for name in model.params.policy.outside_policy:
        assert name not in model.policy_joint_names()
    assert "tail" not in model.policy_joint_names()


def test_knee_axis_and_ratio(model):
    knees = [joint for joint in model.joints if joint.name.endswith("_knee")]
    assert len(knees) == 4
    for joint in knees:
        assert joint.axis == KNEE_RIGHT_HAND_AXIS
        assert joint.drive_ratio == model.params.knee_ratio
        assert joint.drive_ratio == 1.5
    pitches = [joint for joint in model.joints if joint.name.endswith("_hip_pitch")]
    for joint in pitches:
        assert joint.axis == (0.0, 1.0, 0.0)
        assert joint.drive_ratio == 1.0


def test_standing_foot_under_the_hip(model):
    robot = model.params
    pitch = robot.joint_spec("hip_pitch").default_rad
    knee = robot.joint_spec("knee").default_rad
    assert math.isclose(pitch, math.radians(45.5))
    assert math.isclose(knee, math.radians(91.0))
    foot_x, foot_y, foot_z = foot_from_hip(pitch, knee, robot.thigh_m, robot.shank_m)
    assert abs(foot_x) < 2.0e-3
    assert foot_y == 0.0
    # Thigh and shank are 0.2 m. The foot centre sits just above a 0.30 m hip height
    # once the 20 mm ball radius is added.
    assert abs(foot_z + 0.280) < 5.0e-3
    contact = foot_z - robot.foot_diameter_m / 2.0
    assert abs(contact + 0.300) < 5.0e-3


def test_mass_and_shell_in_link_inertia(model):
    robot = model.params
    assert model.shell_mass_kg > 0.5
    assert model.mass_kg <= robot.mass_cap_kg
    floor = robot.actuator.count * robot.actuator.mass_kg + robot.battery.mass_kg
    assert model.mass_kg > floor
    motors = [part for part in model.parts if part.material == "robstride_rs02"]
    assert len(motors) == 12
    assert all(math.isclose(part.mass_kg, robot.actuator.mass_kg) for part in motors)
    for link in model.links:
        shell = sum(part.mass_kg for part in link.parts if part.cosmetic)
        structural = sum(part.mass_kg for part in link.parts if not part.cosmetic)
        assert abs(link.mass_kg - shell - structural) < 1.0e-9
        assert positive_definite(link.inertia)
        assert triangle_inequality(link.inertia)
        if shell > 0.0:
            assert link.mass_kg > structural
    assert abs(sum(link.mass_kg for link in model.links) - model.mass_kg) < 1.0e-9


def test_every_part_is_one_watertight_solid(model):
    names = [part.name for part in model.parts]
    assert len(names) == len(set(names))
    for part in model.parts:
        solid = part.solid
        assert solid.is_valid, part.name
        assert solid.is_manifold, part.name
        assert solid.volume > 0.0, part.name
        watertight, triangles = mesh_watertight(solid, 1.2)
        assert triangles >= 4, part.name
        assert watertight, part.name


def test_left_right_mirror(model):
    for suffix in ("_hip", "_thigh", "_shank"):
        left = model.link("fl" + suffix)
        right = model.link("fr" + suffix)
        assert abs(left.mass_kg - right.mass_kg) < 1.0e-6
        assert abs(left.com_m[0] - right.com_m[0]) < 1.0e-5
        assert abs(left.com_m[1] + right.com_m[1]) < 1.0e-5
        assert abs(left.com_m[2] - right.com_m[2]) < 1.0e-5
        assert abs(left.inertia[0][0] - right.inertia[0][0]) < 1.0e-7
        assert abs(left.inertia[1][1] - right.inertia[1][1]) < 1.0e-7
        assert abs(left.inertia[2][2] - right.inertia[2][2]) < 1.0e-7
        # Products that contain one Y flip sign across the mirror.
        assert abs(left.inertia[0][1] + right.inertia[0][1]) < 1.0e-7
        assert abs(left.inertia[1][2] + right.inertia[1][2]) < 1.0e-7
        assert abs(left.inertia[0][2] - right.inertia[0][2]) < 1.0e-7


def test_rear_cowls_sit_on_the_rear_hip(model):
    by_name = {part.name: part for part in model.parts}
    front = by_name["fl_hip_cowl"].solid.center()
    rear = by_name["rl_hip_cowl"].solid.center()
    spacing = model.params.hip_spacing_m * 1000.0
    assert abs(front.X) < 40.0
    assert abs(rear.X + spacing) < 40.0
    assert front.Y > 80.0
    assert rear.Y > 80.0
    overlap = by_name["fl_hip_cowl"].solid.intersect(
        by_name["haa_actuator_frontl"].solid
    )
    assert _volume(overlap) < 1.0


def _volume(shape) -> float:
    try:
        return float(shape.volume)
    except Exception:
        return sum(float(getattr(item, "volume", 0.0)) for item in shape)
