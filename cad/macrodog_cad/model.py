# SPDX-License-Identifier: Apache-2.0
"""Macro Dog solids.

The load-bearing frame is aluminium plate, carbon-fibre tube, and PA-CF
housings. PETG shells and the head sit outside that frame. Every solid is
built here from parameters. Nothing is read from a mesh.

Lengths inside this module are millimetres. The manifest converts to SI.
"""

from __future__ import annotations

from dataclasses import dataclass

from build123d import Box, Sphere

from macrodog_cad import geom
from macrodog_cad.kernel import (
    as_xyz,
    combine_inertias,
    inertia_about_com,
    mass_of,
)
from macrodog_cad.kinematics import KNEE_RIGHT_HAND_AXIS, leg_stations
from macrodog_contract.params import RobotParams, load_robot

# Published envelopes and ISO bearing tables. Sources are listed in
# cad/PROVENANCE.md. These are numbers, not vendor solids.
_ACTUATOR_OD_MM = 78.5
_ACTUATOR_LENGTH_MM = 45.5
_BEARING_6806 = (30.0, 42.0, 7.0)  # id, od, width
_BEARING_6810 = (50.0, 65.0, 7.0)
_BEARING_6802 = (15.0, 24.0, 5.0)
_TUBE_OD_MM = 25.0
_TUBE_ID_MM = 22.0
_FLANGE_BOLT_MM = 4.3
_WALL_MM = 2.5
_STRUCT_WALL_MM = 2.8
_SHELL_FIT_MM = 0.25
# Yaw axis in the hip_front frame. The neck beam fills the old gap ahead of
# the cowls (they end near x = 64 mm) and stops at this bearing.
_NECK_XYZ_MM = (78.0, 0.0, 42.0)
# Fastener and bearing clearance. Cross-link mates use this gap and no more.
_FIT_MM = 0.25
# Hinges in the head frame. The neck origin is the yaw bearing, not the mouth.
# The jaw pad centre is 80 mm forward of this pin, matching lever_m.
_JAW_HINGE_MM = (100.0, 0.0, -18.0)
# Ear pins sit on the upper sides of the skull. Blades are authored in that frame.
_EAR_HINGE_LEFT_MM = (148.0, 36.0, 30.0)
_EAR_HINGE_RIGHT_MM = (148.0, -36.0, 30.0)
# Servo centres in the head frame. Pitch sits forward of the neck beam so its
# sweep misses the bracket. Roll sits ahead of pitch, one x-gap off, and the
# head shell starts one x-gap ahead of the roll tongue. Roll preserves x.
_PITCH_SERVO_MM = (16.0, 0.0, 42.0)
_ROLL_SERVO_MM = (62.0, 0.0, 42.0)
_YAW_SERVO_MM = (0.0, 27.25, 42.0)

_DENSITY = {
    "aluminum": 2700.0,
    "carbon_fiber": 1600.0,
    "pa_cf": 1200.0,
    "petg": 1270.0,
    "tpu": 1210.0,
    "steel": 7800.0,
}

_COLOR = {
    "aluminum": (0.72, 0.74, 0.76),
    "carbon_fiber": (0.10, 0.10, 0.11),
    "pa_cf": (0.15, 0.15, 0.16),
    "petg": (0.84, 0.81, 0.74),
    "visor": (0.06, 0.06, 0.07),
    "tpu": (0.15, 0.15, 0.16),
    "steel": (0.55, 0.57, 0.60),
    "motor": (0.25, 0.27, 0.30),
    "battery": (0.20, 0.22, 0.18),
    "compute": (0.12, 0.35, 0.28),
    "camera": (0.08, 0.08, 0.09),
    "speaker": (0.25, 0.22, 0.18),
    "eye": (0.85, 0.55, 0.15),
}


@dataclass
class Part:
    """One solid, already posed in its link frame."""

    name: str
    link: str
    solid: object
    material: str
    density_kg_m3: float
    process: str
    source: str
    cosmetic: bool
    load_bearing: bool
    print_up: str = "z"
    mass_override_kg: float | None = None
    appearance: str = ""
    wall_mm: float | None = None

    @property
    def mass_kg(self) -> float:
        return mass_of(self.solid, self.density_kg_m3, self.mass_override_kg)

    def com_m(self) -> tuple[float, float, float]:
        x, y, z = as_xyz(self.solid.center())
        return (x / 1000.0, y / 1000.0, z / 1000.0)

    def inertia(self) -> list[list[float]]:
        return inertia_about_com(self.solid, self.mass_kg)


@dataclass
class Link:
    name: str
    parts: list[Part]
    mass_kg: float
    com_m: tuple[float, float, float]
    inertia: list[list[float]]


@dataclass
class Joint:
    name: str
    joint_type: str
    parent: str
    child: str
    origin_xyz_m: tuple[float, float, float]
    axis: tuple[float, float, float] | None
    lower_rad: float | None
    upper_rad: float | None
    default_rad: float | None
    drive_ratio: float | None
    can_bus: str | None
    can_id: int | None
    policy: bool


@dataclass
class RobotModel:
    params: RobotParams
    parts: list[Part]
    links: list[Link]
    joints: list[Joint]

    def link(self, name: str) -> Link:
        for item in self.links:
            if item.name == name:
                return item
        raise KeyError(name)

    @property
    def mass_kg(self) -> float:
        return sum(link.mass_kg for link in self.links)

    @property
    def shell_mass_kg(self) -> float:
        return sum(part.mass_kg for part in self.parts if part.cosmetic)

    def policy_joint_names(self) -> tuple[str, ...]:
        return tuple(joint.name for joint in self.joints if joint.policy)


_CACHE: dict[str, RobotModel] = {}


def build_robot(robot: RobotParams | None = None) -> RobotModel:
    """Build the rigid robot from ``macrodog_contract.load_robot()``."""

    robot = load_robot() if robot is None else robot
    cached = _CACHE.get(robot.sha256)
    if cached is None:
        cached = _assemble(robot)
        _CACHE[robot.sha256] = cached
    return cached


def _part(name, link, shape, material, process, source, *, cosmetic=False,
          load_bearing=False, print_up="z", mass_override_kg=None, appearance="",
          wall_mm=None):
    color_key = appearance or material
    solid = geom.paint(geom.require_solid(shape, name), _COLOR.get(color_key))
    density = _DENSITY.get(material, 0.0)
    if mass_override_kg is None and density <= 0.0:
        raise RuntimeError(f"{name} needs a density or a mass override")
    return Part(
        name=name,
        link=link,
        solid=solid,
        material=material,
        density_kg_m3=density,
        process=process,
        source=source,
        cosmetic=cosmetic,
        load_bearing=load_bearing,
        print_up=print_up,
        mass_override_kg=mass_override_kg,
        appearance=appearance or material,
        wall_mm=wall_mm,
    )


def _assemble(robot: RobotParams) -> RobotModel:
    parts: list[Part] = []
    parts.extend(_body(robot))
    parts.extend(_head(robot))
    for leg in robot.leg_order:
        parts.extend(_leg(robot, leg))
    links = _links(parts)
    joints = _joints(robot)
    return RobotModel(params=robot, parts=parts, links=links, joints=joints)


def _links(parts: list[Part]) -> list[Link]:
    order: list[str] = []
    grouped: dict[str, list[Part]] = {}
    for part in parts:
        if part.link not in grouped:
            order.append(part.link)
            grouped[part.link] = []
        grouped[part.link].append(part)
    links: list[Link] = []
    for name in order:
        group = grouped[name]
        items = []
        for part in group:
            items.append((part.mass_kg, part.com_m(), part.inertia()))
        mass, com, inertia = combine_inertias(items)
        links.append(Link(name, group, mass, com, inertia))
    return links


def _joints(robot: RobotParams) -> list[Joint]:
    stations = leg_stations(robot)
    bindings = {binding.name: binding for binding in robot.bindings}
    joints: list[Joint] = []
    for name in robot.joint_names:
        leg, suffix = name.split("_", 1)
        spec = robot.joint_spec(suffix)
        binding = bindings[name]
        station = stations[leg]
        if suffix == "hip_abduction":
            parent, child = robot.root_link, f"{leg}_hip"
            origin = station["abduction_xyz"]
            axis = spec.axis
            ratio = 1.0
        elif suffix == "hip_pitch":
            parent, child = f"{leg}_hip", f"{leg}_thigh"
            origin = station["hip_pitch_in_hip"]
            axis = spec.axis
            ratio = 1.0
        else:
            parent, child = f"{leg}_thigh", f"{leg}_shank"
            origin = station["knee_in_thigh"]
            axis = KNEE_RIGHT_HAND_AXIS
            ratio = robot.knee_ratio
        joints.append(
            Joint(
                name=name,
                joint_type="revolute",
                parent=parent,
                child=child,
                origin_xyz_m=origin,
                axis=axis,
                lower_rad=spec.lower_rad,
                upper_rad=spec.upper_rad,
                default_rad=spec.default_rad,
                drive_ratio=ratio,
                can_bus=binding.bus,
                can_id=binding.can_id,
                policy=True,
            )
        )
    # The neck bracket is fixed to the torso. The head bus articulates
    # after that bearing. None of these joints is a locomotion action.
    ox, oy, oz = (item / 1000.0 for item in _NECK_XYZ_MM)
    joints.append(
        _fixed(robot, "head_mount", robot.root_link, "head_yaw_link", (ox, oy, oz))
    )
    chain = (
        ("head_yaw", "head_yaw_link", "head_pitch_link"),
        ("head_pitch", "head_pitch_link", "head_roll_link"),
        ("head_roll", "head_roll_link", "head"),
        ("ear_left", "head", "ear_left"),
        ("ear_right", "head", "ear_right"),
        ("jaw", "head", "jaw"),
    )
    hinge_mm = {
        "jaw": _JAW_HINGE_MM,
        "ear_left": _EAR_HINGE_LEFT_MM,
        "ear_right": _EAR_HINGE_RIGHT_MM,
    }
    for name, parent, child in chain:
        spec = robot.head_joint_spec(name)
        hinge = hinge_mm.get(name, (0.0, 0.0, 0.0))
        joints.append(
            Joint(
                name=name,
                joint_type="revolute",
                parent=parent,
                child=child,
                origin_xyz_m=(hinge[0] / 1000.0, hinge[1] / 1000.0, hinge[2] / 1000.0),
                axis=spec.axis,
                lower_rad=spec.lower_rad,
                upper_rad=spec.upper_rad,
                default_rad=spec.default_rad,
                drive_ratio=1.0,
                can_bus=robot.head_bus,
                can_id=spec.servo_id,
                policy=False,
            )
        )
    return joints


def _fixed(robot, name, parent, child, origin) -> Joint:
    del robot
    return Joint(
        name=name,
        joint_type="fixed",
        parent=parent,
        child=child,
        origin_xyz_m=origin,
        axis=None,
        lower_rad=None,
        upper_rad=None,
        default_rad=None,
        drive_ratio=None,
        can_bus=None,
        can_id=None,
        policy=False,
    )


def _mm(metres: float) -> float:
    return metres * 1000.0


def _actuator(axis: str):
    radius = _ACTUATOR_OD_MM / 2.0
    if axis == "x":
        return geom.cylinder_x(radius, _ACTUATOR_LENGTH_MM)
    if axis == "y":
        return geom.cylinder_y(radius, _ACTUATOR_LENGTH_MM)
    raise ValueError(axis)


def _sleeve(axis: str):
    """PETG sleeve. Radial fit is the 0.25 mm shell gap, wall is 2.5 mm."""

    inner = _ACTUATOR_OD_MM + 2.0 * _SHELL_FIT_MM
    outer = inner + 2.0 * _WALL_MM
    length = _ACTUATOR_LENGTH_MM + 3.0
    if axis == "x":
        return geom.tube_x(outer, inner, length)
    return geom.tube_y(outer, inner, length)


def _body(robot: RobotParams) -> list[Part]:
    """Rigid spine, both hip frames, bay, and the bridge shell. Link: hip_front."""

    link = robot.root_link
    spacing = _mm(robot.hip_spacing_m)
    abd_y = _mm(robot.abduction_axis_y_m)
    parts: list[Part] = []
    stations = leg_stations(robot)

    for module, x_hip, spine_dir in (("front", 0.0, -1.0), ("rear", -spacing, 1.0)):
        parts.append(_part(
            f"pelvis_cross_{module}", link,
            geom.shifted(Box(20.0, 36.0, 10.0), x=x_hip, z=50.0),
            "aluminum", "plate", "cad", load_bearing=True,
        ))
        for side, sign in (("l", 1.0), ("r", -1.0)):
            # Inboard of the abduction actuators (those sit at y = ±abd_y).
            parts.append(_part(
                f"pelvis_plate_{module}{side}", link,
                geom.shifted(Box(90.0, 3.0, 36.0), x=x_hip, y=sign * 16.0, z=28.0),
                "aluminum", "plate", "cad", load_bearing=True,
            ))
            y_abd = sign * abd_y
            parts.append(_part(
                f"haa_actuator_{module}{side}", link,
                geom.shifted(_actuator("x"), x=x_hip + spine_dir * 30.0, y=y_abd),
                "robstride_rs02", "purchased", "datasheet",
                mass_override_kg=robot.actuator.mass_kg, appearance="motor",
            ))
            parts.append(_part(
                f"haa_sleeve_{module}{side}", link,
                geom.shifted(_sleeve("x"), x=x_hip + spine_dir * 30.0, y=y_abd),
                robot.shell_material, "fdm", "cad", cosmetic=True, print_up="x",
                wall_mm=_WALL_MM,
            ))
            bearing_x = x_hip - spine_dir * 38.0
            id_, od, width = _BEARING_6806
            parts.append(_part(
                f"haa_bearing_{module}{side}", link,
                geom.shifted(geom.tube_x(od, id_, width), x=bearing_x, y=y_abd),
                "steel", "purchased", "cad", appearance="steel",
            ))
            parts.append(_part(
                f"yaw_interface_{module}{side}", link,
                _yaw_pad(),
                "pa_cf", "fdm", "cad", load_bearing=True,
            ))
            # The pad is built at the origin. Move it onto the abduction axis.
            parts[-1] = _move(parts[-1], x=x_hip, y=y_abd, z=40.0)

        # Flanges sit outboard of the tube ends. Clamps wrap those ends
        # with a bore larger than the tube, so the solids do not overlap.
        # Carbon tubes run most of the hip spacing, longer than the printer bed.
        tube_end = -spacing / 2.0 - spine_dir * (spacing - 140.0) / 2.0
        parts.append(_part(
            f"spine_flange_{module}", link,
            _spine_flange(),
            "aluminum", "plate", "cad", load_bearing=True,
        ))
        parts[-1] = _move(parts[-1], x=tube_end - spine_dir * 16.0, z=26.0)
        for index, y_tube in enumerate((30.0, -30.0)):
            parts.append(_part(
                f"spine_clamp_{module}_{index}", link,
                _tube_clamp(),
                "pa_cf", "fdm", "cad", load_bearing=True,
            ))
            parts[-1] = _move(parts[-1], x=tube_end + spine_dir * 6.0, y=y_tube, z=26.0)

    tube_length = spacing - 140.0
    tube = geom.tube_x(_TUBE_OD_MM, _TUBE_ID_MM, tube_length)
    for index, y_tube in enumerate((30.0, -30.0)):
        parts.append(_part(
            f"spine_tube_{index}", link,
            geom.shifted(tube, x=-spacing / 2.0, y=y_tube, z=26.0),
            "carbon_fiber", "tube", "cad", load_bearing=True,
        ))
    # Lugs bridge each flange to a clamp. The 6 mm clamp bore stays open.
    half = spacing / 2.0
    span = (spacing - 140.0) / 2.0
    for name, face, direction in (
        ("front", (-half + span + 16.0) - 2.0, -1.0),
        ("rear", (-half - span - 16.0) + 2.0, 1.0),
    ):
        length = 13.75
        start = face + direction * 0.25
        center = start + direction * length / 2.0
        parts.append(_part(
            f"spine_lug_{name}", link,
            geom.shifted(Box(length, 4.0, 12.0), x=center, y=14.0, z=26.0),
            "pa_cf", "fdm", "cad", load_bearing=True, wall_mm=_STRUCT_WALL_MM,
        ))

    parts.extend(_cowls(robot, link, stations))
    parts.extend(_bridge_and_bay(robot, link, spacing))
    parts.extend(_torso_hardware(robot, link, spacing))
    parts.append(_part(
        "tail_mount", link,
        geom.shifted(Box(4.0, 48.0, 36.0), x=-spacing - 78.0, z=28.0),
        "pa_cf", "fdm", "cad", wall_mm=_STRUCT_WALL_MM,
    ))
    parts.append(_part(
        "tail_spar", link,
        geom.shifted(Box(32.75, 2.5, 8.0), x=-spacing - 61.625, y=16.0, z=28.0),
        "pa_cf", "fdm", "cad", load_bearing=True, wall_mm=_STRUCT_WALL_MM,
    ))
    return parts


def _move(part: Part, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> Part:
    """Translate a part that was built at the origin. Used for repeated pads."""

    moved = geom.paint(geom.shifted(part.solid, x=x, y=y, z=z), _COLOR.get(part.appearance))
    return Part(
        name=part.name,
        link=part.link,
        solid=moved,
        material=part.material,
        density_kg_m3=part.density_kg_m3,
        process=part.process,
        source=part.source,
        cosmetic=part.cosmetic,
        load_bearing=part.load_bearing,
        print_up=part.print_up,
        mass_override_kg=part.mass_override_kg,
        appearance=part.appearance,
        wall_mm=part.wall_mm,
    )


def _yaw_pad():
    """Horizontal bolt face. A yaw stage can be inserted here later. v1 has none."""

    pad = geom.tube_z(64.0, 36.0, 3.0)
    holes = geom.bolt_holes_z(6, 50.0, 3.4, 8.0)
    return geom.cut(pad, holes)


def _spine_flange():
    """Shared SpineInterface. Both hip modules carry the same pattern."""

    plate = Box(4.0, 84.0, 68.0)
    holes = []
    for y_pos, z_pos in ((-26.0, -18.0), (-26.0, 18.0), (26.0, -18.0), (26.0, 18.0)):
        holes.append(geom.shifted(geom.cylinder_x(_FLANGE_BOLT_MM / 2.0, 12.0), y=y_pos, z=z_pos))
    for z_pos in (-8.0, 8.0):
        holes.append(geom.shifted(geom.cylinder_x(2.0, 12.0), z=z_pos))
    return geom.cut(plate, holes)


def _tube_clamp():
    block = Box(28.0, 36.0, 36.0)
    bore = geom.cylinder_x((_TUBE_OD_MM + 0.6) / 2.0, 40.0)
    return block - bore


def _cowls(robot: RobotParams, link: str, stations) -> list[Part]:
    """One rounded hip blister per leg, printed in PETG, fixed to the body."""

    shape = geom.hollow_x(
        [
            (-50.0, 26.0, 20.0),
            (-16.0, 36.0, 28.0),
            (18.0, 38.0, 30.0),
            (50.0, 26.0, 20.0),
        ],
        _WALL_MM,
    )
    parts = []
    for leg, station in stations.items():
        x = station["abduction_xyz"][0] * 1000.0
        y = station["abduction_xyz"][1] * 1000.0
        # Sit the blister over the abduction actuator and the leg root.
        y_center = y + station["side"] * 32.0
        placed = geom.shifted(shape, x=x, y=y_center, z=16.0)
        # Keep the shell wall off the actuator and its sleeve.
        tunnel = geom.shifted(
            geom.cylinder_x(46.0, 120.0),
            x=x + station["spine_dir"] * 30.0,
            y=y,
        )
        parts.append(_part(
            f"{leg}_hip_cowl", link,
            placed - tunnel,
            robot.shell_material, "fdm", "cad", cosmetic=True, print_up="z",
            wall_mm=_WALL_MM,
        ))
    return parts


def _bridge_and_bay(robot: RobotParams, link: str, spacing: float) -> list[Part]:
    mid = -spacing / 2.0
    bridge = geom.shell_x(
        [
            (mid - 90.0, 36.0, 16.0),
            (mid, 46.0, 20.0),
            (mid + 90.0, 36.0, 16.0),
        ],
        _WALL_MM,
    )
    # shell_x stations are absolute x, so the shape is already placed.
    bridge = geom.shifted(bridge, z=64.0)
    bridge = geom.cut(bridge, _bridge_vents(mid))
    tray = _tray()
    battery = Box(128.0, 82.0, 28.0)
    jetson = Box(103.0, 90.5, 34.8)
    harness = Box(80.0, 40.0, 16.0)
    parts = [
        _part("bridge_shell", link, bridge, robot.shell_material, "fdm", "cad",
              cosmetic=True, print_up="z", wall_mm=_WALL_MM),
        _part("electronics_tray", link, geom.shifted(tray, x=mid, z=-11.0),
              robot.shell_material, "fdm", "cad", print_up="z", wall_mm=_WALL_MM),
        _part("battery_pack", link, geom.shifted(battery, x=mid - 54.0, z=-14.5),
              "lipo", "purchased", "datasheet",
              mass_override_kg=robot.battery.mass_kg, appearance="battery"),
        _part("compute", link, geom.shifted(jetson, x=mid + 66.0, z=-11.0),
              "electronics", "purchased", "datasheet",
              mass_override_kg=0.176, appearance="compute"),
        _part("harness", link, geom.shifted(harness, x=mid, y=68.25, z=18.0),
              "copper", "allowance", "estimate",
              mass_override_kg=0.03, appearance="compute"),
        _part("fasteners", link, geom.shifted(Box(36.0, 24.0, 8.5), x=mid, z=21.5),
              "steel", "allowance", "estimate",
              mass_override_kg=0.03, appearance="steel"),
    ]
    return parts


def _bridge_vents(mid: float):
    """Intake over the fan and exhaust further back along the bay.

    Narrow slots leave a rib between them, so the shell stays one solid.
    """

    slots = []
    for x_pos in (mid + 70.0, mid + 55.0, mid + 20.0, mid - 10.0):
        for y_pos in (-8.0, 0.0, 8.0):
            slots.append(geom.shifted(Box(8.0, 3.2, 18.0), x=x_pos, y=y_pos, z=80.0))
    return slots


def _tray():
    """Open PETG bay. Walls are a printed housing, not part of the load frame."""

    # Floor and low rails. A full tub at 2.5 mm was heavier than the bay needs.
    floor = Box(230.0, 108.0, _WALL_MM)
    side = Box(230.0, _WALL_MM, 10.0)
    end = Box(_WALL_MM, 108.0, 10.0)
    return geom.fuse([
        floor,
        geom.shifted(side, y=54.0 - _WALL_MM / 2.0, z=5.0),
        geom.shifted(side, y=-(54.0 - _WALL_MM / 2.0), z=5.0),
        geom.shifted(end, x=115.0 - _WALL_MM / 2.0, z=5.0),
        geom.shifted(end, x=-(115.0 - _WALL_MM / 2.0), z=5.0),
    ])


def _head(robot: RobotParams) -> list[Part]:
    """Neck stages, head shell, jaw, and ears. Frames sit at the yaw bearing."""

    servo = {item.part: item for item in robot.head_servos}
    neck = servo["feetech_sts3215"]
    ear = servo["feetech_sts3032"]
    parts: list[Part] = []
    parts.extend(_neck_stages(robot, neck.mass_kg))
    parts.extend(_head_shell_and_face(robot))
    parts.extend(_jaw(robot, neck.mass_kg))
    parts.extend(_ears(robot, ear.mass_kg))
    return parts


def _servo_box():
    """STS3215 case, 45.2 × 24.7 × 35 mm. The long axis is local x."""

    return Box(45.2, 24.7, 35.0)


def _at(shape, x: float = 0.0, y: float = 0.0, z: float = 0.0):
    return geom.shifted(shape, x=x, y=y, z=z)


def _neck_stages(robot: RobotParams, servo_mass: float) -> list[Part]:
    """Bolted yaw, pitch, and roll stack. Every cross-link face is a fastener gap.

    Pitch about y preserves y, so the cradle cheeks stay 0.25 mm off the pitch
    servo through the whole pitch range. Roll about x preserves x, so the
    tongue stays 0.25 mm off the pitch servo and 0.25 mm off the head shell.
    The yaw servo is bolted through the cradle cheek, above the neck beam.
    """

    del robot
    servo = _servo_box()
    pitch = _at(servo, *_PITCH_SERVO_MM)
    roll_servo = _at(servo, *_ROLL_SERVO_MM)
    yaw_servo = _at(servo, *_YAW_SERVO_MM)
    return [
        _part("yaw_ring", "head_yaw_link", _yaw_cradle(), "pa_cf", "fdm", "cad",
              load_bearing=True, wall_mm=2.8),
        _part("head_yaw_servo", "head_yaw_link", yaw_servo,
              "feetech_sts3215", "purchased", "datasheet",
              mass_override_kg=servo_mass, appearance="motor"),
        _part("yaw_hood", "head_yaw_link", _yaw_hood(), "petg", "fdm", "cad",
              cosmetic=True, wall_mm=_WALL_MM),
        _part("head_pitch_servo", "head_pitch_link", pitch,
              "feetech_sts3215", "purchased", "datasheet",
              mass_override_kg=servo_mass, appearance="motor"),
        _part("pitch_bracket", "head_pitch_link", _pitch_bracket(),
              "pa_cf", "fdm", "cad", load_bearing=True, wall_mm=_STRUCT_WALL_MM),
        _part("head_roll_servo", "head_roll_link", roll_servo,
              "feetech_sts3215", "purchased", "datasheet",
              mass_override_kg=servo_mass, appearance="motor"),
        _part("roll_bracket", "head_roll_link", _roll_bracket(),
              "pa_cf", "fdm", "cad", load_bearing=True, wall_mm=_STRUCT_WALL_MM),
    ]


def _yaw_cradle():
    """Yaw ring plus the double-shear cheeks that carry the pitch servo.

    Each cheek is above the neck beam, so yaw cannot swing it into the bracket.
    The webs drop into the ring on its forward side, which stays clear of the
    beam through ±75°.
    """

    ring = _at(geom.tube_z(34.5, 28.5, 6.0), z=-6.0)
    cheeks = []
    for sign in (1.0, -1.0):
        cheek = _at(Box(28.0, 2.8, 28.0), x=8.0, y=sign * 14.0, z=26.0)
        # x stays outside the spigot (r = 14) and inside the ring wall.
        web = _at(Box(8.0, 2.8, 24.0), x=11.0, y=sign * 14.0, z=4.0)
        cheeks.append(geom.fuse([cheek, web]))
    return geom.fuse([ring, *cheeks])


def _yaw_hood():
    """Lid biting the yaw-servo case. It stays above the neck and off the pitch servo."""

    return _at(Box(48.0, 28.0, 2.5), x=_YAW_SERVO_MM[0], y=_YAW_SERVO_MM[1], z=60.75)


def _pitch_bracket():
    """Top strap and a belly plate. Both bite the pitch-servo case."""

    x, _y, z = _PITCH_SERVO_MM
    strap = _at(Box(36.0, 20.0, 4.0), x=x, z=z + 16.0)
    belly = _at(Box(36.0, 20.0, 3.0), x=x, z=z - 16.2)
    rib = _at(Box(8.0, 8.0, 36.0), x=x - 4.0, z=z)
    return geom.fuse([strap, belly, rib])


def _roll_bracket():
    """Tongue from the pitch-servo face to the head-shell rear face.

    Back face x = 38.85 (0.25 mm past the pitch servo). Front face x = 86.75
    (0.25 mm short of the shell). A lid bites the roll-servo case.
    """

    tongue = _at(Box(47.9, 10.0, 12.0), x=62.8, z=42.0)
    rib = _at(Box(8.0, 8.0, 20.0), x=62.0, z=51.0)
    lid = _at(Box(40.0, 28.0, 2.8), x=62.0, z=60.2)
    sides = [
        _at(Box(36.0, 3.0, 32.0), x=62.0, y=sign * 13.2, z=46.0)
        for sign in (1.0, -1.0)
    ]
    return geom.fuse([tongue, rib, lid, *sides])


def _head_shell_and_face(robot: RobotParams) -> list[Part]:
    """Dog head. The rear face is one fit gap ahead of the roll tongue.

    Nose stations match the visor flange that closes the old slivers. The
    skull, jaw clevis, and ear clevises are one PA-CF solid bolted into that
    shell. Servos for the jaw and the ears are housed on the skull.
    """

    link = "head"
    shell = geom.hollow_x(
        [
            (87.0, 28.0, 50.0),
            (115.0, 36.0, 28.0),
            (148.0, 36.0, 26.0),
            (164.0, 34.0, 24.0),
            (176.0, 22.0, 16.0),
            (190.0, 12.0, 8.0),
        ],
        _WALL_MM,
    )
    # Visor window is smaller than the pane. Flanges and tabs close the slivers.
    opening = geom.shifted(Box(16.0, 28.0, 10.0), x=176.0, z=4.0)
    camera_pocket = geom.shifted(Box(22.0, 44.0, 16.0), x=148.0, z=6.0)
    speaker_pocket = geom.shifted(geom.cylinder_z(18.0, 14.0), x=150.0, z=-10.0)
    mic_pocket = geom.shifted(geom.cylinder_x(7.0, 16.0), x=182.0, z=-2.0)
    eye_pockets = [
        geom.shifted(Box(10.0, 14.0, 10.0), x=162.0, y=sign * 16.0, z=10.0)
        for sign in (1.0, -1.0)
    ]
    # Mouth slot for the jaw beam, and sockets so the ears can fold ±90°.
    # The slot is proud of the shell wall. A grazing cut leaves a non-manifold edge.
    mouth = geom.shifted(Box(120.0, 20.0, 80.0), x=140.0, z=-45.0)
    ear_sockets = [
        geom.shifted(Box(28.0, 36.0, 34.0), x=148.0, y=sign * 26.0, z=36.0)
        for sign in (1.0, -1.0)
    ]
    shell = geom.cut(
        shell,
        [opening, camera_pocket, speaker_pocket, mic_pocket, *eye_pockets, mouth, *ear_sockets],
    )
    # Pane is 8 mm wider and 6 mm taller than the 44 × 16 opening, so the
    # flange overlaps the shell. Tabs seat in the recess with the fit gap.
    # Pane is 6 mm wider and 4 mm taller than the opening, on the shell wall.
    pane = geom.shifted(Box(4.15, 40.0, 18.0), x=175.0, z=4.0)
    tabs = []
    for y_pos, z_pos in ((-16.0, 4.0), (16.0, 4.0), (0.0, 10.0), (0.0, -2.0)):
        tabs.append(geom.shifted(Box(2.2, 3.0, 2.5), x=176.4, y=y_pos, z=z_pos))
    visor = geom.fuse([pane, *tabs])
    camera = geom.shifted(Box(18.0, 36.0, 12.0), x=150.0, z=6.0)
    bezel = geom.shifted(geom.tube_x(48.0, 40.0, 3.0), x=156.0, z=6.0)
    speaker = geom.shifted(geom.cylinder_z(16.0, 10.0), x=150.0, z=-8.0)
    grille = geom.shifted(Box(28.0, 28.0, 2.5), x=150.0, z=-16.0)
    mic = geom.shifted(geom.cylinder_x(5.0, 10.0), x=180.0, z=-2.0)
    isolator = geom.shifted(geom.tube_x(12.0, 9.0, 3.0), x=176.0, z=-2.0)
    eyes = []
    for side, sign in (("left", 1.0), ("right", -1.0)):
        eyes.append(_part(
            f"eye_{side}", link,
            geom.shifted(Box(4.0, 10.0, 6.0), x=164.0, y=sign * 16.0, z=10.0),
            "oled", "purchased", "datasheet",
            mass_override_kg=0.006, appearance="eye",
        ))
    chin = geom.shifted(Box(14.0, 20.0, 6.0), x=168.0, z=-14.0)
    return [
        _part("head_shell", link, shell, robot.shell_material, "fdm", "cad",
              cosmetic=True, print_up="z", wall_mm=_WALL_MM),
        _part("visor", link, visor, robot.shell_material, "fdm", "cad",
              cosmetic=True, appearance="visor", wall_mm=_WALL_MM),
        _part("camera", link, camera, "orbbec", "purchased", "datasheet",
              mass_override_kg=0.098, appearance="camera"),
        _part("camera_bezel", link, bezel, "pa_cf", "fdm", "cad",
              wall_mm=_STRUCT_WALL_MM),
        _part("speaker", link, speaker, "speaker", "purchased", "datasheet",
              mass_override_kg=0.032, appearance="speaker"),
        _part("speaker_grille", link, grille, robot.shell_material, "fdm", "cad",
              cosmetic=True, wall_mm=_WALL_MM),
        _part("amplifier", link, geom.shifted(Box(16.0, 12.0, 3.0), x=148.0, z=-4.0),
              "electronics", "purchased", "datasheet",
              mass_override_kg=0.008, appearance="compute"),
        _part("microphone", link, mic, "microphone", "purchased", "datasheet",
              mass_override_kg=0.008, appearance="compute"),
        _part("mic_isolator", link, isolator, "tpu", "fdm", "cad"),
        *eyes,
        _part("chin_bumper", link, chin, "tpu", "fdm", "cad"),
        _part("head_skull", link, _skull(), "pa_cf", "fdm", "cad",
              load_bearing=True, wall_mm=_STRUCT_WALL_MM),
    ]


def _skull():
    """One PA-CF frame: shell rib, jaw bearing, and both ear clevises.

    The jaw bearing is a tube along y, 0.25 mm off the jaw pin. Each ear
    clevis is a pair of bored lugs along x, open above so the blade can fold.
    """

    rib = _at(Box(8.0, 16.0, 16.0), x=91.0)
    spine = _at(Box(74.0, 8.0, 8.0), x=125.0, z=2.0)
    # Web stops behind the pin. Plates flank it with a 0.25 mm end gap.
    web = _at(Box(7.0, 8.0, 28.0), x=92.0, z=-8.0)
    bridge = _at(Box(8.6, 22.0, 14.0), x=91.4, z=-18.0)
    plates = [
        _at(Box(16.0, 4.0, 16.0), x=100.0, y=sign * 9.0, z=-18.0)
        for sign in (1.0, -1.0)
    ]
    jaw = geom.fuse([bridge, *plates])
    ears = []
    for sign, hinge in ((1.0, _EAR_HINGE_LEFT_MM), (-1.0, _EAR_HINGE_RIGHT_MM)):
        hx, hy, hz = hinge
        post = _at(Box(8.0, 40.0, 16.0), x=hx, y=sign * 16.0, z=8.0)
        riser = _at(Box(8.0, 10.0, 12.0), x=hx, y=sign * 32.0, z=16.0)
        # The bar sits below the blade's folded path.
        bar = _at(Box(20.0, 8.0, 6.0), x=hx, y=hy - sign * 2.0, z=hz - 12.0)
        lugs = []
        for end in (-1.0, 1.0):
            lug = _at(Box(5.0, 12.0, 18.0), x=hx + end * 9.0, y=hy, z=hz - 3.0)
            bore = geom.shifted(geom.cylinder_x(3.45, 8.0), x=hx + end * 9.0, y=hy, z=hz)
            lugs.append(lug - bore)
        ears.append(geom.fuse([post, riser, bar, *lugs]))
    return geom.fuse([rib, spine, web, jaw, *ears])


def _jaw(robot: RobotParams, servo_mass: float) -> list[Part]:
    """Jaw in the hinge frame. The pad centre is 80 mm forward of the pin.

    The servo is bolted to the skull, on the head link. The pin runs between
    the clevis plates with one fit gap at each end.
    """

    del robot
    # Pin radius 4.0 in a 4.25 bore. The beam stays inside that bore.
    pin = geom.cylinder_y(4.0, 13.5)
    beam = _at(Box(78.0, 6.0, 4.0), x=41.0)
    pad = _at(Box(16.0, 16.0, 6.0), x=80.0)
    # Servo in the head frame, overlapping the clevis plates, clear of the beam.
    servo = _at(_servo_box(), x=112.0, z=6.0)
    return [
        _part("jaw_servo", "head", servo, "feetech_sts3215", "purchased", "datasheet",
              mass_override_kg=servo_mass, appearance="motor"),
        _part("jaw_barrel", "jaw", pin, "pa_cf", "fdm", "cad", load_bearing=True),
        _part("jaw_beam", "jaw", beam, "pa_cf", "fdm", "cad",
              load_bearing=True, wall_mm=_STRUCT_WALL_MM),
        _part("jaw_pad", "jaw", pad, "tpu", "fdm", "cad"),
    ]


def _ears(robot: RobotParams, servo_mass: float) -> list[Part]:
    """Ear servos on the skull. Each blade is pinned to its clevis."""

    parts = []
    for side, sign in (("left", 1.0), ("right", -1.0)):
        servo_shape = _at(Box(32.0, 12.0, 27.5), x=148.0, y=sign * 20.0, z=10.0)
        parts.append(_part(
            f"ear_servo_{side}", "head", servo_shape,
            "feetech_sts3032", "purchased", "datasheet",
            mass_override_kg=servo_mass, appearance="motor",
        ))
        parts.append(_part(
            f"ear_{side}", f"ear_{side}", _ear_blade(sign),
            robot.shell_material, "fdm", "cad", cosmetic=True, wall_mm=_WALL_MM,
        ))
    return parts


def _ear_blade(sign: float):
    """Pin on the hinge axis, blade above it. ``sign`` is the outward y direction."""

    # Radius 3.20 in a 3.45 bore. The leaf stays between the clevis cheeks in x.
    pin = geom.cylinder_x(3.2, 15.5)
    root = _at(Box(6.0, 6.0, 6.0), y=sign * 2.5, z=3.5)
    leaf = _at(Box(4.0, 4.0, 18.0), y=sign * 3.0, z=14.0)
    return geom.fuse([pin, root, leaf])


def _torso_hardware(robot: RobotParams, link: str, spacing: float) -> list[Part]:
    """Safety, power, tether, cooling, and the neck beam. All on the root link."""

    shell = robot.shell_material
    mid = -spacing / 2.0
    parts: list[Part] = []
    parts.append(_part(
        "neck_bracket", link, _neck_bracket(),
        "pa_cf", "fdm", "cad", load_bearing=True, wall_mm=3.0,
    ))
    # IMU on a post at the spine centre, above the tubes and on the centreline.
    parts.append(_part(
        "imu_post", link,
        geom.shifted(Box(16.0, 16.0, 18.0), x=mid, z=44.0),
        "pa_cf", "fdm", "cad", load_bearing=True, wall_mm=_STRUCT_WALL_MM,
    ))
    parts.append(_part(
        "imu_board", link,
        geom.shifted(Box(18.0, 14.0, 3.0), x=mid, z=54.75),
        "fr4", "purchased", "estimate",
        mass_override_kg=0.008, appearance="compute",
    ))
    parts.append(_part(
        "bno085_footprint", link,
        geom.shifted(Box(16.0, 12.0, 1.6), x=mid + 17.25, z=56.0),
        "fr4", "purchased", "estimate",
        mass_override_kg=0.003, appearance="compute",
    ))
    # Guarded latching e-stop on the rear top. The guard is a ring, not a cover.
    parts.append(_part(
        "estop_button", link,
        geom.shifted(geom.cylinder_z(12.0, 22.0), x=-spacing + 40.0, z=86.0),
        "estop", "purchased", "datasheet",
        mass_override_kg=0.045, appearance="steel",
    ))
    parts.append(_part(
        "estop_guard", link,
        geom.shifted(geom.tube_z(28.0, 22.0, 16.0), x=-spacing + 40.0, z=92.0),
        "pa_cf", "fdm", "cad", load_bearing=True, wall_mm=_STRUCT_WALL_MM,
    ))
    # Bracket from the rear flange up to the guard. The button stays where it is.
    parts.append(_part(
        "estop_bracket", link,
        geom.shifted(Box(4.0, 8.0, 30.0), x=-spacing + 54.0, z=75.25),
        "pa_cf", "fdm", "cad", load_bearing=True, wall_mm=_STRUCT_WALL_MM,
    ))
    parts.append(_part(
        "charge_port", link,
        geom.shifted(geom.cylinder_y(9.0, 16.0), x=-spacing + 70.0, y=62.0, z=20.0),
        "connector", "purchased", "datasheet",
        mass_override_kg=0.018, appearance="steel",
    ))
    parts.append(_part(
        "charge_boss", link,
        geom.shifted(Box(8.0, 12.0, 8.0), x=-spacing + 70.0, y=54.25, z=20.0),
        "pa_cf", "fdm", "cad", load_bearing=True, wall_mm=_STRUCT_WALL_MM,
    ))
    parts.extend(_gantry(link, mid))
    parts.append(_part(
        "battery_hatch", link,
        geom.shifted(Box(90.0, 70.0, 3.0), x=mid - 40.0, z=-28.0),
        shell, "fdm", "cad", cosmetic=True, print_up="z", wall_mm=_WALL_MM,
    ))
    parts.append(_part(
        "antispark_switch", link,
        geom.shifted(Box(46.0, 28.0, 18.0), x=mid - 20.0, z=8.0),
        "switch", "purchased", "datasheet",
        mass_override_kg=0.040, appearance="steel",
    ))
    parts.append(_part(
        "main_fuse", link,
        geom.shifted(Box(20.0, 10.0, 8.0), x=mid + 10.0, z=8.0),
        "fuse", "purchased", "datasheet",
        mass_override_kg=0.012, appearance="steel",
    ))
    for index, y_pos in enumerate((-18.0, 18.0)):
        parts.append(_part(
            f"motor_fuse_{index}", link,
            geom.shifted(Box(16.0, 8.0, 6.0), x=mid + 28.0, y=y_pos, z=8.0),
            "fuse", "purchased", "datasheet",
            mass_override_kg=0.008, appearance="steel",
        ))
    parts.append(_part(
        "debug_cover", link,
        geom.shifted(Box(36.0, 3.0, 22.0), x=mid + 66.0, y=55.75, z=4.0),
        shell, "fdm", "cad", cosmetic=True, wall_mm=_WALL_MM,
    ))
    parts.append(_part(
        "cooling_fan", link,
        geom.shifted(Box(40.0, 40.0, 10.0), x=mid + 90.0, z=8.0),
        "fan", "purchased", "datasheet",
        mass_override_kg=0.022, appearance="compute",
    ))
    parts.append(_part(
        "heat_set_inserts", link,
        geom.shifted(Box(20.0, 12.0, 6.0), x=mid, y=-40.0, z=20.0),
        "brass", "purchased", "estimate",
        mass_override_kg=0.040, appearance="steel",
    ))
    parts.extend(_bumpers(link, spacing, mid))
    parts.extend(_cable_furniture(link, spacing, mid))
    return parts


def _neck_bracket():
    """Beam from the front pelvis to the yaw spigot, with a cable bore and bolt ears.

    The spigot is the same solid as the beam, so the head is not floating.
    Bore wall is 3 mm. Bolt ears stop 0.3 mm short of the pelvis plates.
    """

    # Stop the beam before the yaw ring (ring OD starts near x = 61).
    # The web runs under the ring and into the spigot, so the two do not intersect.
    beam = geom.shifted(Box(34.0, 24.0, 16.0), x=41.0, z=42.0)
    # Riser stays behind the yaw ring. The tongue runs under the ring into the spigot.
    riser = geom.shifted(Box(16.0, 14.0, 16.0), x=50.0, z=34.0)
    web = geom.shifted(Box(18.0, 12.0, 3.2), x=63.0, z=31.0)
    spigot = geom.shifted(
        geom.cylinder_z(14.0, 10.0),
        x=_NECK_XYZ_MM[0],
        z=_NECK_XYZ_MM[2] - 7.0,
    )
    bore = geom.shifted(geom.cylinder_x(5.0, 46.0), x=44.0, z=42.0)
    ears = []
    holes = []
    for y_pos in (-12.0, 12.0):
        ears.append(geom.shifted(Box(16.0, 4.4, 8.0), x=34.0, y=y_pos, z=38.0))
        holes.append(geom.shifted(geom.cylinder_y(2.2, 12.0), x=34.0, y=y_pos, z=38.0))
    return geom.cut(geom.fuse([beam, riser, web, spigot, *ears]), [bore, *holes])


def _gantry(link: str, mid: float) -> list[Part]:
    """Aluminium carry loop bolted to clamps on the spine tubes, outside the shell."""

    parts = []
    for index, y_tube in enumerate((30.0, -30.0)):
        parts.append(_part(
            f"gantry_clamp_{index}", link,
            _gantry_clamp(mid, y_tube),
            "aluminum", "machined", "cad", load_bearing=True,
        ))
        sign = 1.0 if y_tube > 0 else -1.0
        parts.append(_part(
            f"gantry_upright_{index}", link,
            geom.shifted(Box(6.0, 6.0, 72.0), x=mid, y=sign * 66.0, z=72.0),
            "aluminum", "tube", "cad", load_bearing=True,
        ))
        # Foot closes the upright to the clamp. One fit gap off the clamp.
        parts.append(_part(
            f"gantry_foot_{index}", link,
            geom.shifted(Box(8.0, 18.0, 6.0), x=mid, y=sign * 57.25, z=41.0),
            "pa_cf", "fdm", "cad", load_bearing=True, wall_mm=_STRUCT_WALL_MM,
        ))
    parts.append(_part(
        "gantry_handle", link,
        geom.shifted(Box(10.0, 140.0, 6.0), x=mid, z=111.4),
        "aluminum", "tube", "cad", load_bearing=True,
    ))
    return parts


def _gantry_clamp(x: float, y: float):
    block = geom.shifted(Box(24.0, 36.0, 20.0), x=x, y=y, z=36.0)
    bore = geom.shifted(geom.cylinder_x((_TUBE_OD_MM + 0.6) / 2.0, 30.0), x=x, y=y, z=26.0)
    hole = geom.shifted(geom.cylinder_z(2.1, 16.0), x=x, y=y, z=42.0)
    return geom.cut(block, [bore, hole])


def _bumpers(link: str, spacing: float, mid: float) -> list[Part]:
    belly = _part(
        "belly_skid", link,
        geom.shifted(Box(150.0, 72.0, 3.0), x=mid, z=-31.25),
        "tpu", "fdm", "cad",
    )
    corners = []
    for index, (x_pos, y_pos) in enumerate(
        ((20.8, 66.6), (20.8, -66.6), (-spacing + 20.0, 70.0), (-spacing + 20.0, -70.0))
    ):
        corners.append(_part(
            f"corner_bumper_{index}", link,
            geom.shifted(Box(18.0, 14.0, 8.0), x=x_pos, y=y_pos, z=6.0),
            "tpu", "fdm", "cad",
        ))
    return [belly, *corners]


def _cable_furniture(link: str, spacing: float, mid: float) -> list[Part]:
    """Channels and zip-tie anchors. Service loops sit on the parent side of a joint."""

    # Two lengths, each under the 250 mm bed, with a 2 mm splice gap.
    parts = []
    for index, sign in enumerate((-1.0, 1.0)):
        parts.append(_part(
            f"spine_cable_channel_{index}", link,
            geom.shifted(_u_channel(140.0), x=mid + sign * 71.0, z=40.0),
            "pa_cf", "fdm", "cad", wall_mm=_STRUCT_WALL_MM,
        ))
    for index, x_pos in enumerate((0.0, -spacing)):
        for side, y_pos in enumerate((40.0, -40.0)):
            parts.append(_part(
                f"hip_service_loop_{index}_{side}", link,
                geom.shifted(geom.tube_y(13.6, 8.0, 8.0), x=x_pos, y=y_pos, z=18.0),
                "pa_cf", "fdm", "cad", wall_mm=_STRUCT_WALL_MM,
            ))
            parts.append(_part(
                f"hip_zip_anchor_{index}_{side}", link,
                _zip_anchor(x_pos, y_pos, 9.45),
                "pa_cf", "fdm", "cad", wall_mm=_STRUCT_WALL_MM,
            ))
    parts.append(_part(
        "neck_service_loop", link,
        geom.shifted(geom.tube_z(13.6, 8.0, 8.0), x=60.0, z=28.0),
        "pa_cf", "fdm", "cad", wall_mm=_STRUCT_WALL_MM,
    ))
    parts.append(_part(
        "neck_zip_anchor", link,
        _zip_anchor(48.0, 0.0, 30.0),
        "pa_cf", "fdm", "cad", wall_mm=_STRUCT_WALL_MM,
    ))
    return parts


def _u_channel(length: float):
    """Open PA-CF channel. Walls are 2.8 mm, so it is not a solid bar."""

    floor = Box(length, 12.0, _STRUCT_WALL_MM)
    wall = Box(length, _STRUCT_WALL_MM, 6.0)
    return geom.fuse([
        floor,
        geom.shifted(wall, y=6.0 - _STRUCT_WALL_MM / 2.0, z=3.0),
        geom.shifted(wall, y=-(6.0 - _STRUCT_WALL_MM / 2.0), z=3.0),
    ])


def _zip_anchor(x: float, y: float, z: float):
    tab = geom.shifted(Box(10.0, 8.0, 3.0), x=x, y=y, z=z)
    hole = geom.shifted(geom.cylinder_z(1.6, 8.0), x=x, y=y, z=z)
    return geom.cut(tab, [hole])


def _ear_fin():
    from build123d import Ellipse, Plane, Pos, loft

    stations = ((0.0, 10.0, 8.0), (5.0, 22.0, 16.0), (9.0, 16.0, 12.0), (13.0, 6.0, 4.0))
    faces = [Pos(0, y, 0) * (Plane.XZ * Ellipse(x_r, z_r)) for y, x_r, z_r in stations]
    return loft(faces)


def _leg(robot: RobotParams, leg: str) -> list[Part]:
    """One 3-DoF leg. Right legs are the left solids reflected across XZ."""

    station = leg_stations(robot)[leg]
    side = station["side"]
    spine_dir = station["spine_dir"]
    parts = _leg_positive(robot, leg, spine_dir)
    if side < 0.0:
        parts = [_reflect(part) for part in parts]
    return parts


def _reflect(part: Part) -> Part:
    reflected = geom.paint(geom.mirror_y(part.solid), _COLOR.get(part.appearance))
    return Part(
        name=part.name,
        link=part.link,
        solid=reflected,
        material=part.material,
        density_kg_m3=part.density_kg_m3,
        process=part.process,
        source=part.source,
        cosmetic=part.cosmetic,
        load_bearing=part.load_bearing,
        print_up=part.print_up,
        mass_override_kg=part.mass_override_kg,
        appearance=part.appearance,
        wall_mm=part.wall_mm,
    )


def _leg_positive(robot: RobotParams, leg: str, spine_dir: float) -> list[Part]:
    """Left-hand geometry: +y is outboard. ``spine_dir`` points toward the spine."""

    thigh = _mm(robot.thigh_m)
    shank = _mm(robot.shank_m)
    offset = _mm(robot.abduction_offset_m)
    foot_r = _mm(robot.foot_diameter_m) / 2.0
    hip = f"{leg}_hip"
    thigh_link = f"{leg}_thigh"
    shank_link = f"{leg}_shank"
    parts: list[Part] = []

    parts.append(_part(
        f"{leg}_yoke", hip, _yoke(offset, spine_dir),
        "pa_cf", "fdm", "cad", load_bearing=True,
    ))
    id_, od, width = _BEARING_6810
    parts.append(_part(
        f"{leg}_hfe_bearing", hip,
        geom.shifted(geom.tube_y(od, id_, width), y=offset),
        "steel", "purchased", "cad", appearance="steel",
    ))
    # Hip-pitch actuator is coaxial with the joint and inboard of it,
    # clear of the yoke bar that runs above the actuator.
    hfe_y = offset - 32.0
    parts.append(_part(
        f"{leg}_hfe_actuator", hip,
        geom.shifted(_actuator("y"), y=hfe_y),
        "robstride_rs02", "purchased", "datasheet",
        mass_override_kg=robot.actuator.mass_kg, appearance="motor",
    ))
    parts.append(_part(
        f"{leg}_hfe_sleeve", hip,
        geom.shifted(_sleeve("y"), y=hfe_y),
        robot.shell_material, "fdm", "cad", cosmetic=True, print_up="z",
        wall_mm=_WALL_MM,
    ))

    parts.append(_part(
        f"{leg}_thigh_plates", thigh_link, _thigh_plates(thigh),
        "aluminum", "plate", "cad", load_bearing=True,
    ))
    knee_act_y = 58.0
    parts.append(_part(
        f"{leg}_knee_actuator", thigh_link,
        geom.shifted(_actuator("y"), y=knee_act_y),
        "robstride_rs02", "purchased", "datasheet",
        mass_override_kg=robot.actuator.mass_kg, appearance="motor",
    ))
    parts.append(_part(
        f"{leg}_knee_sleeve", thigh_link,
        geom.shifted(_sleeve("y"), y=knee_act_y),
        robot.shell_material, "fdm", "cad", cosmetic=True, print_up="z",
        wall_mm=_WALL_MM,
    ))
    driver_r = 16.0
    driven_r = driver_r * robot.knee_ratio
    parts.append(_part(
        f"{leg}_driver_pulley", thigh_link,
        geom.shifted(geom.tube_y(driver_r * 2.0, 8.0, 6.0), y=28.0),
        "aluminum", "turned", "cad", load_bearing=True,
    ))
    parts.append(_part(
        f"{leg}_belt", thigh_link, _belt(thigh, driver_r, driven_r),
        "pa_cf", "fdm", "cad", load_bearing=True,
    ))
    parts.append(_part(
        f"{leg}_thigh_shell", thigh_link,
        _limb_shell(thigh - 52.0, 22.0, 32.0, 16.0, 24.0, -48.0),
        robot.shell_material, "fdm", "cad", cosmetic=True, print_up="z",
        wall_mm=_WALL_MM,
    ))

    parts.append(_part(
        f"{leg}_shank_tube", shank_link, _shank_tube(shank, foot_r),
        "carbon_fiber", "tube", "cad", load_bearing=True, print_up="z",
    ))
    parts.append(_part(
        f"{leg}_driven_pulley", shank_link,
        geom.shifted(geom.tube_y(driven_r * 2.0, 8.0, 6.0), y=42.0),
        "aluminum", "turned", "cad", load_bearing=True,
    ))
    id_, od, width = _BEARING_6802
    for index, y_pos in enumerate((8.0, 16.0)):
        parts.append(_part(
            f"{leg}_knee_bearing_{index}", shank_link,
            geom.shifted(geom.tube_y(od, id_, width), y=y_pos),
            "steel", "purchased", "cad", appearance="steel",
        ))
    ankle_z = -(shank - foot_r - 10.0)
    parts.append(_part(
        f"{leg}_ankle_flange", shank_link, _ankle_flange(ankle_z),
        "pa_cf", "fdm", "cad", load_bearing=True,
    ))
    parts.append(_part(
        f"{leg}_foot_core", shank_link,
        geom.shifted(Sphere(foot_r - 6.0), z=-shank),
        "pa_cf", "fdm", "cad", load_bearing=True,
    ))
    parts.append(_part(
        f"{leg}_foot_tread", shank_link,
        geom.shifted(geom.hollow_sphere(foot_r, foot_r - 2.5), z=-shank),
        "tpu", "fdm", "cad",
    ))
    parts.append(_part(
        f"{leg}_shank_shell", shank_link,
        _limb_shell(shank - foot_r - 36.0, 16.0, 24.0, 12.0, 18.0, -30.0),
        robot.shell_material, "fdm", "cad", cosmetic=True, print_up="z",
        wall_mm=_WALL_MM,
    ))
    parts.append(_part(
        f"{leg}_knee_service_loop", thigh_link,
        geom.shifted(geom.tube_y(12.0, 6.4, 6.0), y=28.0, z=-thigh + 24.0),
        "pa_cf", "fdm", "cad", wall_mm=2.8,
    ))
    parts.append(_part(
        f"{leg}_knee_zip_anchor", thigh_link,
        geom.shifted(Box(8.0, 6.0, 3.0), y=20.0, z=-thigh + 28.0),
        "pa_cf", "fdm", "cad", wall_mm=3.0,
    ))
    return parts


def _yoke(offset: float, spine_dir: float):
    """PA-CF yoke. The hip-pitch actuator occupies y < offset-23, so the bar is above it."""

    housing = geom.shifted(geom.tube_y(71.2, 65.6, 14.0), y=offset)
    bar = geom.shifted(Box(14.0, offset + 6.0, 12.0), y=(offset - 8.0) / 2.0, z=54.0)
    # Sit on the housing wall, above the bearing bore.
    drop = geom.shifted(Box(10.0, 12.0, 22.0), y=offset + 4.0, z=46.0)
    shaft = geom.shifted(geom.cylinder_x(12.0, 34.0), x=-spine_dir * 18.0)
    web = geom.shifted(Box(14.0, 10.0, 48.0), y=-10.0, z=28.0)
    return geom.fuse([housing, bar, drop, shaft, web])


def _thigh_plates(thigh: float):
    length = thigh - 24.0
    plate_a = geom.shifted(Box(22.0, 2.5, length), y=8.0, z=-thigh / 2.0)
    plate_b = geom.shifted(Box(22.0, 2.5, length), y=24.0, z=-thigh / 2.0)
    pin_a = geom.shifted(geom.cylinder_y(4.0, 22.0), y=16.0, z=-36.0)
    pin_b = geom.shifted(geom.cylinder_y(4.0, 22.0), y=16.0, z=-(thigh - 36.0))
    return geom.fuse([plate_a, plate_b, pin_a, pin_b])


def _belt(thigh: float, driver_r: float, driven_r: float):
    """A plain loop standing in for the 1.5:1 remote drive. No tooth profile."""

    reach = thigh - driven_r - 8.0
    outer = geom.shifted(Box(driver_r + driven_r, 3.2, reach), y=16.0, z=-reach / 2.0 - 6.0)
    inner = geom.shifted(
        Box(10.0, 10.0, reach - driver_r - driven_r),
        y=16.0,
        z=-reach / 2.0 - 6.0,
    )
    return outer - inner


def _limb_shell(length: float, x0: float, y0: float, x1: float, y1: float, z_top: float):
    """Tapered open tube. ``z_top`` is where the wide end sits in the link frame."""

    shell = geom.shell_z(
        [
            (0.0, x1, y1),
            (length * 0.45, (x0 + x1) * 0.55, (y0 + y1) * 0.55),
            (length, x0, y0),
        ],
        _WALL_MM,
    )
    # Narrow end at z=0. Park the wide end at z_top.
    return geom.shifted(shell, z=z_top - length)


def _shank_tube(shank: float, foot_r: float):
    # Stop short of the ankle flange, which sits just above the ball.
    length = shank - foot_r - 28.0
    return geom.shifted(geom.tube_z(22.0, 18.0, length), z=-(length / 2.0 + 14.0))


def _ankle_flange(z: float):
    """Bolt circle that a future ankle can replace. v1 carries the ball foot."""

    disk = geom.shifted(geom.cylinder_z(18.0, 5.0), z=z)
    holes = geom.bolt_holes_z(4, 26.0, 4.3, 12.0, z=z)
    return geom.cut(disk, holes)

