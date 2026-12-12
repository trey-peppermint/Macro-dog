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
    "pitch_bracket",
    "head_roll_servo",
    "roll_bracket",
    "head_shell",
    "head_skull",
    "jaw_beam",
    "jaw_barrel",
    "jaw_servo",
    "ear_left",
    "ear_right",
    "ear_servo_left",
    "ear_servo_right",
    "chin_bumper",
    "camera_bezel",
    "speaker_grille",
    "jaw_horn",
    "jaw_pad",
    "ear_horn_left",
    "ear_horn_right",
)

# Devices that must sit in separate bays. Mounts may be closer; these may not.
_BAY = (
    "camera",
    "camera_bezel",
    "eye_left",
    "eye_right",
    "speaker",
    "amplifier",
    "microphone",
    "ear_servo_left",
    "ear_servo_right",
    "jaw_servo",
)
# Jaw parts that sweep through the mouth. Face cosmetics must stay 0.5 mm clear.
_JAW_SWEEP = ("jaw_beam", "jaw_pad", "jaw_barrel")
_JAW_FACE = ("speaker_grille", "chin_bumper", "camera_bezel")

# A part farther than this from every other in-scope part is floating.
_FLOAT_MM = 0.5
# Designed fastener and bearing gaps. Anything wider fails the named mates.
_MATE_MM = 0.35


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
    found.extend(_mate_problems(model))
    found.extend(_vent_problems(model))
    found.extend(_assembly_problems(model))
    found.extend(_bay_problems(model))
    found.extend(_jaw_clearance(model))
    found.extend(_range_problems(model))
    return found


def _mate_problems(model: RobotModel) -> list[str]:
    """Named structural gaps. Each one is fastener or bearing clearance."""

    parts = {part.name: part for part in model.parts}
    origin = _origin(model)
    pairs = (
        ("jaw_barrel", "head_skull"),
        ("jaw_horn", "jaw_barrel"),
        ("jaw_horn", "jaw_servo"),
        ("ear_left", "head_skull"),
        ("ear_right", "head_skull"),
        ("ear_horn_left", "ear_left"),
        ("ear_horn_left", "ear_servo_left"),
        ("ear_horn_right", "ear_right"),
        ("ear_horn_right", "ear_servo_right"),
        ("head_pitch_servo", "yaw_ring"),
        ("roll_bracket", "head_pitch_servo"),
        ("head_roll_servo", "roll_bracket"),
        ("head_shell", "roll_bracket"),
    )
    found = []
    placed = {name: _world(parts, name, origin) for name, _other in pairs}
    placed.update({other: _world(parts, other, origin) for _name, other in pairs})
    for left, right in pairs:
        gap = float(placed[left].distance(placed[right]))
        if gap > _MATE_MM:
            found.append(
                f"{left} to {right} gap is {gap:.3f} mm, expected <= {_MATE_MM:.2f} mm"
            )
    return found


def _vent_problems(model: RobotModel) -> list[str]:
    """The bridge grille is a real cut, and the ribs between slots remain."""

    from build123d import Box

    from macrodog_cad import geom

    bridge = next(part.solid for part in model.parts if part.name == "bridge_shell")
    mid = -model.params.hip_spacing_m * 1000.0 / 2.0
    found = []
    for label, x_pos in (("intake", mid + 70.0), ("exhaust", mid - 10.0)):
        probe = geom.shifted(Box(4.0, 1.5, 6.0), x=x_pos, z=80.0)
        volume = _overlap_mm3(bridge, probe)
        if volume > 1.0:
            found.append(f"bridge {label} vent is still solid ({volume:.1f} mm^3)")
    rib = geom.shifted(Box(4.0, 1.5, 6.0), x=mid + 70.0, y=4.0, z=80.0)
    if _overlap_mm3(bridge, rib) < 5.0:
        found.append("bridge vent ribs were removed with the slots")
    return found


def _placed(model: RobotModel, pose: dict | None = None):
    """Every solid in the assembled pose. ``pose`` overrides joint angles in radians."""

    from macrodog_cad.model import link_location

    placed = []
    boxes = []
    for part in model.parts:
        solid = link_location(model.params, part.link, pose) * part.solid
        placed.append(solid)
        boxes.append(_box(solid))
    return placed, boxes


def _assembly_problems(model: RobotModel) -> list[str]:
    """One connected robot, and no shared volume except the visor flange.

    Close pairs are unioned first, so a part that is already tied in is not
    measured against the rest of its component. Overlaps still are.
    """

    parts = list(model.parts)
    placed, boxes = _placed(model)
    parent = list(range(len(parts)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    candidates = []
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            separation = _box_gap(boxes[i], boxes[j])
            if separation <= _FLOAT_MM + 0.05:
                candidates.append((separation, i, j))
    candidates.sort()
    nearest: dict[tuple[int, int], float] = {}
    overlaps: list[str] = []
    for separation, i, j in candidates:
        same = find(i) == find(j)
        if same and separation > 0.0:
            continue
        gap = float(placed[i].distance(placed[j]))
        pair = (i, j)
        nearest[pair] = gap
        if gap <= _FLOAT_MM:
            parent[find(i)] = find(j)
        if separation > 0.0 or gap > 0.0:
            continue
        names = {parts[i].name, parts[j].name}
        if names == {"head_shell", "visor"}:
            continue
        volume = _overlap_mm3(placed[i], placed[j])
        if volume > 1.0:
            overlaps.append(
                f"{parts[i].name} overlaps {parts[j].name} by {volume:.1f} mm^3"
            )

    groups: dict[int, list[int]] = {}
    for index in range(len(parts)):
        groups.setdefault(find(index), []).append(index)
    found: list[str] = []
    if len(groups) > 1:
        found.append(f"assembly graph has {len(groups)} components, expected 1")
        main = max(groups, key=lambda key: len(groups[key]))
        for key, members in groups.items():
            if key == main:
                continue
            outside = [index for index in range(len(parts)) if find(index) != key]
            best_gap = float("inf")
            best_pair = (members[0], outside[0])
            for index in members:
                for other in outside:
                    pair = (index, other) if index < other else (other, index)
                    gap = nearest.get(pair)
                    if gap is None:
                        gap = _box_gap(boxes[index], boxes[other])
                    if gap < best_gap:
                        best_gap = gap
                        best_pair = (index, other)
            left, right = best_pair
            if (left, right) not in nearest and (right, left) not in nearest:
                best_gap = float(placed[left].distance(placed[right]))
            found.append(
                f"{parts[left].name} is {best_gap:.2f} mm from {parts[right].name}"
            )
    found.extend(overlaps)
    return found


def _bay_problems(model: RobotModel) -> list[str]:
    """Camera, eyes, speaker, amp, mic, and the ear/jaw servos stay 0.5 mm apart."""

    parts = {part.name: part for part in model.parts}
    origin = _origin(model)
    placed = {name: _world(parts, name, origin) for name in _BAY if name in parts}
    names = list(placed)
    found = []
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            gap = float(placed[left].distance(placed[right]))
            if gap < 0.5:
                found.append(f"{left} to {right} is {gap:.3f} mm, bays need >= 0.5 mm")
    return found


def _jaw_clearance(model: RobotModel) -> list[str]:
    """Closed through fully open, the jaw stays 0.5 mm off the mouth cosmetics."""

    from macrodog_cad.model import link_location

    wanted = set(_JAW_SWEEP) | set(_JAW_FACE)
    parts = [part for part in model.parts if part.name in wanted]
    found = []
    for deg in (0.0, 15.0, 30.0, 45.0):
        pose = {"jaw": math.radians(deg)}
        placed = {
            part.name: link_location(model.params, part.link, pose) * part.solid
            for part in parts
        }
        for jaw in _JAW_SWEEP:
            for face in _JAW_FACE:
                gap = float(placed[jaw].distance(placed[face]))
                if gap < 0.5:
                    found.append(
                        f"jaw {deg:.0f} deg: {jaw} to {face} is {gap:.3f} mm, need >= 0.5 mm"
                    )
    return found


def _box(solid) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    box = solid.bounding_box()
    low, high = box.min, box.max
    return (low.X, low.Y, low.Z), (high.X, high.Y, high.Z)


def _box_gap(left, right) -> float:
    gap = 0.0
    for axis in range(3):
        gap += max(0.0, left[0][axis] - right[1][axis], right[0][axis] - left[1][axis]) ** 2
    return math.sqrt(gap)


def _overlap_mm3(shape, probe) -> float:
    hit = shape.intersect(probe)
    try:
        solids = list(hit.solids())
    except Exception:
        return 0.0
    if not solids:
        return 0.0
    return sum(float(solid.volume) for solid in solids)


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
        boxes = {name: _box(solid) for name, solid in placed.items()}
        names = list(placed)
        for index, left in enumerate(names):
            for right in names[index + 1 :]:
                if parts[left].link == parts[right].link:
                    continue
                if _box_gap(boxes[left], boxes[right]) >= 0.15:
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
    # Jaw and ear frames are the hinge, not the yaw bearing.
    hinge = _hinge(parts, link)
    if link == "jaw":
        base = base * Pos(*hinge) * Rot(0, math.degrees(angles.get("jaw", 0.0)), 0)
    elif link == "ear_left":
        base = base * Pos(*hinge) * Rot(math.degrees(angles.get("ear_left", 0.0)), 0, 0)
    elif link == "ear_right":
        base = base * Pos(*hinge) * Rot(math.degrees(angles.get("ear_right", 0.0)), 0, 0)
    return base * part.solid


def _hinge(parts, link: str) -> tuple[float, float, float]:
    """Joint origin in millimetres. Head-frame parts stay at the yaw bearing."""

    del parts
    from macrodog_cad.model import _EAR_HINGE_LEFT_MM, _EAR_HINGE_RIGHT_MM, _JAW_HINGE_MM

    if link == "jaw":
        return _JAW_HINGE_MM
    if link == "ear_left":
        return _EAR_HINGE_LEFT_MM
    if link == "ear_right":
        return _EAR_HINGE_RIGHT_MM
    return (0.0, 0.0, 0.0)
