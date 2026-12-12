# SPDX-License-Identifier: Apache-2.0
"""Connectivity, visor overlap, and head-range clearance.

Distances are millimetres between the generated solids. The neck bearing is
a 0.25 mm radial fit, not a fused joint, so a small positive gap there is
the designed clearance. A gap near 30 mm is the floating head this audit
rejects.
"""

from __future__ import annotations

import math

from build123d import Pos, Rot

from macrodog_cad.model import RobotModel

# Parts whose sweep is checked at each head-joint limit.
_WATCH = (
    "neck_bracket",
    "yaw_ring",
    "head_yaw_servo",
    "head_pitch_servo",
    "head_roll_servo",
    "head_shell",
    "jaw_beam",
    "jaw_servo",
    "ear_left",
    "ear_right",
)


def measure(model: RobotModel) -> dict[str, float]:
    """Numbers the design review asked to see. All lengths are millimetres."""

    parts = {part.name: part for part in model.parts}
    origin = _origin(model)
    neck = parts["neck_bracket"].solid
    ring = _world(parts, "yaw_ring", origin)
    shell = parts["head_shell"].solid
    visor = parts["visor"].solid
    overlap = shell.intersect(visor)
    try:
        overlap_mm3 = float(overlap.volume)
    except Exception:
        overlap_mm3 = sum(float(solid.volume) for solid in overlap.solids())
    return {
        "neck_to_yaw_ring_mm": float(neck.distance(ring)),
        "neck_to_pelvis_left_mm": float(neck.distance(parts["pelvis_plate_frontl"].solid)),
        "neck_to_pelvis_right_mm": float(neck.distance(parts["pelvis_plate_frontr"].solid)),
        "visor_flange_overlap_mm3": overlap_mm3,
    }


def problems(model: RobotModel) -> list[str]:
    """Empty when the head is mounted, the visor is closed, and the range is clear."""

    found: list[str] = []
    robot = model.params
    numbers = measure(model)
    gap = numbers["neck_to_yaw_ring_mm"]
    if not 0.15 <= gap <= 0.40:
        found.append(f"neck-to-yaw-ring gap is {gap:.3f} mm, expected the 0.25 mm bearing fit")
    for side in ("left", "right"):
        plate = numbers[f"neck_to_pelvis_{side}_mm"]
        if not 0.15 <= plate <= 0.45:
            found.append(f"neck-to-pelvis {side} gap is {plate:.3f} mm, expected the 0.3 mm bolt gap")
    if numbers["visor_flange_overlap_mm3"] < 150.0:
        found.append(
            "visor flange overlap is "
            f"{numbers['visor_flange_overlap_mm3']:.1f} mm^3, the slivers are not closed"
        )
    if not 0.2 <= robot.shell_fit_mm <= 0.3:
        found.append(f"shell fit {robot.shell_fit_mm} mm is outside 0.2 to 0.3")
    if not 2.5 <= robot.shell_wall_mm <= 3.0:
        found.append(f"shell wall {robot.shell_wall_mm} mm is outside 2.5 to 3.0")
    for part in model.parts:
        if part.wall_mm is None:
            continue
        if not 2.5 <= part.wall_mm <= 3.0:
            found.append(f"{part.name} wall {part.wall_mm} mm is outside 2.5 to 3.0")
    found.extend(_range_problems(model))
    return found


def _range_problems(model: RobotModel) -> list[str]:
    parts = {part.name: part for part in model.parts}
    origin = _origin(model)
    limits = {spec.name: (spec.lower_rad, spec.upper_rad) for spec in model.params.head_joints}
    poses: list[tuple[str, dict[str, float]]] = [("home", {})]
    for name, (lower, upper) in limits.items():
        poses.append((f"{name} lower", {name: lower}))
        poses.append((f"{name} upper", {name: upper}))
    found: list[str] = []
    for label, pose in poses:
        placed = {name: _world(parts, name, origin, **pose) for name in _WATCH if name in parts}
        names = list(placed)
        for index, left in enumerate(names):
            for right in names[index + 1 :]:
                if parts[left].link == parts[right].link:
                    continue
                gap = float(placed[left].distance(placed[right]))
                if gap < 0.15:
                    found.append(f"{label}: {left} intersects {right} ({gap:.2f} mm)")
    return found


def _origin(model: RobotModel) -> tuple[float, float, float]:
    joint = next(item for item in model.joints if item.name == "head_mount")
    return (
        joint.origin_xyz_m[0] * 1000.0,
        joint.origin_xyz_m[1] * 1000.0,
        joint.origin_xyz_m[2] * 1000.0,
    )


def _world(parts, name: str, origin: tuple[float, float, float], **angles: float):
    part = parts[name]
    link = part.link
    yaw = math.degrees(angles.get("head_yaw", 0.0))
    pitch = math.degrees(angles.get("head_pitch", 0.0))
    roll = math.degrees(angles.get("head_roll", 0.0))
    if link == "hip_front":
        return part.solid
    base = Pos(*origin) * Rot(0, 0, yaw)
    if link == "head_yaw_link":
        return base * part.solid
    base = base * Rot(0, pitch, 0)
    if link == "head_pitch_link":
        return base * part.solid
    base = base * Rot(roll, 0, 0)
    if link == "head_roll_link":
        return base * part.solid
    if link == "jaw":
        base = base * Rot(0, math.degrees(angles.get("jaw", 0.0)), 0)
    elif link == "ear_left":
        base = base * Rot(math.degrees(angles.get("ear_left", 0.0)), 0, 0)
    elif link == "ear_right":
        base = base * Rot(math.degrees(angles.get("ear_right", 0.0)), 0, 0)
    return base * part.solid
