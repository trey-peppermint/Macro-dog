# SPDX-License-Identifier: Apache-2.0

"""Typed loader for ``params/robot.toml``.

The TOML file is the only place geometry, joint ranges, and the hardware
selection are written. Public lengths are metres and public angles are
radians. Decision locks (joint order, RS02, buses, pack, computer, camera,
IMU, structure, shells) are rejected here if the file drifts away from them.
"""

from __future__ import annotations

import hashlib
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from macrodog_contract.errors import ContractError

PARAMS_PATH = Path("params") / "robot.toml"

LEG_ORDER = ("fl", "fr", "rl", "rr")
JOINT_SUFFIXES = ("hip_abduction", "hip_pitch", "knee")
HEAD_JOINT_ORDER = (
    "head_yaw",
    "head_pitch",
    "head_roll",
    "ear_left",
    "ear_right",
    "jaw",
)
OUTSIDE_POLICY = (
    "head_yaw",
    "head_pitch",
    "head_roll",
    "ear_left",
    "ear_right",
    "jaw",
    "visor",
    "speaker",
    "microphone",
    "eyes",
    "tail",
    "camera",
)
JOINT_AXES = {
    "hip_abduction": (1.0, 0.0, 0.0),
    "hip_pitch": (0.0, 1.0, 0.0),
    "knee": (0.0, 1.0, 0.0),
}
_SPEED_ABS_TOL_RAD_S = 0.1

_TOP_LEVEL = (
    "robot",
    "frames",
    "leg",
    "body",
    "joints",
    "actuator",
    "bus",
    "can_ids",
    "battery",
    "pdb",
    "compute",
    "camera",
    "imu",
    "structure",
    "shell",
    "policy",
    "bolt_on",
    "bringup",
    "interfaces",
    "head",
    "head_joints",
    "hardware",
)


@dataclass(frozen=True)
class JointSpec:
    """Limits for one joint type, shared by all four legs."""

    name: str
    axis: tuple[float, float, float]
    lower_deg: float
    upper_deg: float
    default_deg: float
    peak_nm: float
    rated_nm: float
    no_load_rad_s: float

    @property
    def lower_rad(self) -> float:
        return math.radians(self.lower_deg)

    @property
    def upper_rad(self) -> float:
        return math.radians(self.upper_deg)

    @property
    def default_rad(self) -> float:
        return math.radians(self.default_deg)


@dataclass(frozen=True)
class JointBinding:
    """One policy joint: name, SocketCAN bus, and actuator id."""

    name: str
    bus: str
    can_id: int


@dataclass(frozen=True)
class ActuatorSpec:
    part: str
    count: int
    mode: str
    peak_nm: float
    rated_nm: float
    mass_kg: float
    supply_min_v: float
    supply_max_v: float
    no_load_rpm_at_48v: float
    price_usd: float
    price_date: str


@dataclass(frozen=True)
class BatterySpec:
    chemistry: str
    series_cells: int
    pack: str
    nominal_v: float
    min_v: float
    max_v: float
    capacity_ah: float
    mass_kg: float
    warn_v: float
    trip_v: float

    @property
    def energy_wh(self) -> float:
        return self.nominal_v * self.capacity_ah


@dataclass(frozen=True)
class PdbSpec:
    name: str
    distributes: str
    motor_power_topology: str
    main_fuse_a: float
    hip_module_fuse_a: float
    logic_power_upstream_of_estop: bool


@dataclass(frozen=True)
class HeadServoSpec:
    part: str
    sku: str
    stall_nm: float
    rated_nm: float
    no_load_rad_s: float
    mass_kg: float
    supply_v: float


@dataclass(frozen=True)
class HeadJointSpec:
    """One head-bus joint. Not a locomotion action."""

    name: str
    axis: tuple[float, float, float]
    lower_deg: float
    upper_deg: float
    default_deg: float
    peak_nm: float
    rated_nm: float
    no_load_rad_s: float
    part: str
    servo_id: int
    torque_limited: bool

    @property
    def lower_rad(self) -> float:
        return math.radians(self.lower_deg)

    @property
    def upper_rad(self) -> float:
        return math.radians(self.upper_deg)

    @property
    def default_rad(self) -> float:
        return math.radians(self.default_deg)


@dataclass(frozen=True)
class HardwareFeatures:
    estop: str
    estop_cuts: str
    logic_stays_up: bool
    charge_port: str
    shore_power: bool
    gantry: str
    battery_hatch: str
    antispark: bool
    debug_cover: str
    cooling: str
    paw_tread: str
    drop_bumpers: str
    inserts: tuple[str, ...]
    dynamic_joint_nuts: str
    print_wall_mm: tuple[float, float]
    shell_fit_mm: tuple[float, float]


@dataclass(frozen=True)
class PolicySpec:
    control_hz: float
    action: str
    action_scale_rad: float
    outside_policy: tuple[str, ...]

    @property
    def period_s(self) -> float:
        return 1.0 / self.control_hz


@dataclass(frozen=True)
class RobotParams:
    """Loaded v1 robot. Joint order is ``leg order × joint suffixes``."""

    path: Path
    sha256: str
    schema_version: int
    name: str
    frame: str
    root_link: str
    spine: str
    spine_interface: str
    knees: str
    feet: str
    mass_nominal_kg: float
    mass_cap_kg: float
    thigh_m: float
    shank_m: float
    foot_diameter_m: float
    abduction_offset_m: float
    knee_drive: str
    knee_ratio: float
    hip_spacing_m: float
    abduction_axis_y_m: float
    track_width_m: float
    joint_specs: tuple[JointSpec, ...]
    actuator: ActuatorSpec
    can_bitrate: int
    bindings: tuple[JointBinding, ...]
    battery: BatterySpec
    pdb: PdbSpec
    compute_board: str
    camera_vendor: str
    camera_location: str
    imu_primary: str
    imu_cross_check: str
    structure_materials: tuple[str, ...]
    shell_material: str
    shell_bed_mm: tuple[float, float, float]
    shell_plate_mm: float
    shell_fit_mm: float
    shell_wall_mm: float
    shell_covers: tuple[str, ...]
    policy: PolicySpec
    head_joints: tuple[HeadJointSpec, ...]
    head_servos: tuple[HeadServoSpec, ...]
    head_bus: str
    head_protocol: str
    head_baud: int
    hardware: HardwareFeatures
    bolt_on: tuple[tuple[str, str], ...]
    one_leg_rig: str
    shared_interfaces: tuple[str, ...]

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(binding.name for binding in self.bindings)

    @property
    def head_joint_names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.head_joints)

    @property
    def leg_order(self) -> tuple[str, ...]:
        return LEG_ORDER

    @property
    def joint_suffixes(self) -> tuple[str, ...]:
        return JOINT_SUFFIXES

    def joint_spec(self, suffix: str) -> JointSpec:
        for spec in self.joint_specs:
            if spec.name == suffix:
                return spec
        raise ContractError(f"unknown joint type {suffix!r}")

    def head_joint_spec(self, name: str) -> HeadJointSpec:
        for spec in self.head_joints:
            if spec.name == name:
                return spec
        raise ContractError(f"unknown head joint {name!r}")

    @property
    def head_default_position_rad(self) -> tuple[float, ...]:
        return tuple(spec.default_rad for spec in self.head_joints)

    @property
    def head_lower_rad(self) -> tuple[float, ...]:
        return tuple(spec.lower_rad for spec in self.head_joints)

    @property
    def head_upper_rad(self) -> tuple[float, ...]:
        return tuple(spec.upper_rad for spec in self.head_joints)

    def _per_joint(self, select) -> tuple[float, ...]:
        values: list[float] = []
        for name in self.joint_names:
            suffix = name.split("_", 1)[1]
            values.append(select(self.joint_spec(suffix)))
        return tuple(values)

    @property
    def default_position_rad(self) -> tuple[float, ...]:
        return self._per_joint(lambda spec: spec.default_rad)

    @property
    def lower_rad(self) -> tuple[float, ...]:
        return self._per_joint(lambda spec: spec.lower_rad)

    @property
    def upper_rad(self) -> tuple[float, ...]:
        return self._per_joint(lambda spec: spec.upper_rad)


def default_params_path() -> Path:
    """Find ``params/robot.toml`` by walking up from this package, then cwd."""

    starts = [Path(__file__).resolve(), Path.cwd().resolve()]
    seen: set[Path] = set()
    for start in starts:
        for parent in (start, *start.parents):
            if parent in seen:
                continue
            seen.add(parent)
            candidate = parent / PARAMS_PATH
            if candidate.is_file():
                return candidate
    raise ContractError(f"could not find {PARAMS_PATH.as_posix()}")


def load_robot(path: Path | str | None = None) -> RobotParams:
    """Load and check ``params/robot.toml``."""

    resolved = Path(path) if path is not None else default_params_path()
    if not resolved.is_file():
        raise ContractError(f"parameter file does not exist: {resolved}")
    raw = resolved.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeError as exc:
        raise ContractError(f"{resolved} is not UTF-8") from exc
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ContractError(f"{resolved} is not valid TOML: {exc}") from exc
    if not isinstance(data, dict):
        raise ContractError(f"{resolved} must be a TOML table")
    return _build(resolved, hashlib.sha256(raw).hexdigest(), data)


def _build(path: Path, digest: str, data: Mapping[str, object]) -> RobotParams:
    _exact_keys(data, _TOP_LEVEL, "robot.toml")
    robot = _table(data, "robot")
    frames = _table(data, "frames")
    leg = _table(data, "leg")
    body = _table(data, "body")
    joints = _table(data, "joints")
    actuator_table = _table(data, "actuator")
    bus = _table(data, "bus")
    can_ids = _table(data, "can_ids")
    battery_table = _table(data, "battery")
    pdb_table = _table(data, "pdb")
    compute = _table(data, "compute")
    camera = _table(data, "camera")
    imu = _table(data, "imu")
    structure = _table(data, "structure")
    shell = _table(data, "shell")
    policy_table = _table(data, "policy")
    bolt_on = _table(data, "bolt_on")
    bringup = _table(data, "bringup")
    interfaces = _table(data, "interfaces")
    head_table = _table(data, "head")
    head_joints_table = _table(data, "head_joints")
    hardware_table = _table(data, "hardware")

    _exact_keys(
        robot,
        (
            "schema_version",
            "name",
            "frame",
            "root_link",
            "spine",
            "spine_interface",
            "knees",
            "feet",
            "mass_nominal_kg",
            "mass_cap_kg",
        ),
        "robot",
    )
    schema_version = _int(robot, "schema_version", "robot")
    _eq(schema_version, 1, "robot.schema_version")
    _eq(_string(robot, "name", "robot"), "macro-dog", "robot.name")
    _eq(_string(robot, "frame", "robot"), "x_forward_y_left_z_up", "robot.frame")
    _eq(_string(robot, "root_link", "robot"), "hip_front", "robot.root_link")
    _eq(_string(robot, "spine", "robot"), "rigid", "robot.spine")
    _eq(
        _string(robot, "spine_interface", "robot"),
        "standard_flange",
        "robot.spine_interface",
    )
    _eq(_string(robot, "knees", "robot"), "backward", "robot.knees")
    _eq(_string(robot, "feet", "robot"), "ball", "robot.feet")
    mass_nominal = _float(robot, "mass_nominal_kg", "robot")
    mass_cap = _float(robot, "mass_cap_kg", "robot")
    _eq(mass_nominal, 9.5, "robot.mass_nominal_kg")
    _eq(mass_cap, 10.5, "robot.mass_cap_kg")

    _exact_keys(
        frames,
        ("positive_hip_abduction", "positive_hip_pitch", "positive_knee"),
        "frames",
    )
    _eq(
        _string(frames, "positive_hip_abduction", "frames"),
        "right_hand_about_plus_x",
        "frames.positive_hip_abduction",
    )
    _eq(
        _string(frames, "positive_hip_pitch", "frames"),
        "thigh_rearward",
        "frames.positive_hip_pitch",
    )
    _eq(
        _string(frames, "positive_knee", "frames"),
        "flexion_backward",
        "frames.positive_knee",
    )

    _exact_keys(
        leg,
        (
            "order",
            "joints",
            "thigh_mm",
            "shank_mm",
            "foot_diameter_mm",
            "abduction_offset_mm",
            "knee_drive",
            "knee_ratio",
        ),
        "leg",
    )
    _eq(_strings(leg, "order", "leg"), LEG_ORDER, "leg.order")
    _eq(_strings(leg, "joints", "leg"), JOINT_SUFFIXES, "leg.joints")
    thigh_mm = _positive(leg, "thigh_mm", "leg")
    shank_mm = _positive(leg, "shank_mm", "leg")
    foot_diameter_mm = _positive(leg, "foot_diameter_mm", "leg")
    abduction_offset_mm = _positive(leg, "abduction_offset_mm", "leg")
    _eq(_string(leg, "knee_drive", "leg"), "remote_hip_axis", "leg.knee_drive")
    knee_ratio = _float(leg, "knee_ratio", "leg")
    _eq(knee_ratio, 1.5, "leg.knee_ratio")

    _exact_keys(
        body,
        ("hip_spacing_mm", "abduction_axis_y_mm", "track_width_mm"),
        "body",
    )
    hip_spacing_mm = _positive(body, "hip_spacing_mm", "body")
    abduction_axis_y_mm = _positive(body, "abduction_axis_y_mm", "body")
    track_width_mm = _positive(body, "track_width_mm", "body")
    expected_track = 2.0 * (abduction_axis_y_mm + abduction_offset_mm)
    if not math.isclose(track_width_mm, expected_track, rel_tol=0.0, abs_tol=1e-6):
        raise ContractError(
            "body.track_width_mm must equal "
            "2 * (abduction_axis_y_mm + leg.abduction_offset_mm)"
        )

    specs = _joint_specs(joints)
    _check_stand_pose(specs)
    actuator = _actuator(actuator_table)
    battery = _battery(battery_table)
    _check_joint_actuator(specs, actuator, knee_ratio, battery.nominal_v)
    bitrate, bindings = _buses(bus, can_ids)
    pdb = _pdb(pdb_table)
    compute_board = _compute(compute)
    camera_vendor, camera_location = _camera(camera)
    imu_primary, imu_cross_check = _imu(imu)
    materials = _structure(structure)
    shell_material, shell_bed, shell_plate, shell_fit, shell_wall, shell_covers = _shell(
        shell
    )
    policy = _policy(policy_table)
    bolt_pairs = _bolt_on(bolt_on)
    one_leg_rig = _bringup(bringup)
    shared = _interfaces(interfaces)
    head_joints, head_servos, head_bus, head_protocol, head_baud = _head(
        head_table, head_joints_table
    )
    hardware = _hardware(hardware_table)

    if actuator.count != len(bindings):
        raise ContractError("actuator.count must equal the number of joint bindings")

    return RobotParams(
        path=path,
        sha256=digest,
        schema_version=schema_version,
        name="macro-dog",
        frame="x_forward_y_left_z_up",
        root_link="hip_front",
        spine="rigid",
        spine_interface="standard_flange",
        knees="backward",
        feet="ball",
        mass_nominal_kg=mass_nominal,
        mass_cap_kg=mass_cap,
        thigh_m=thigh_mm / 1000.0,
        shank_m=shank_mm / 1000.0,
        foot_diameter_m=foot_diameter_mm / 1000.0,
        abduction_offset_m=abduction_offset_mm / 1000.0,
        knee_drive="remote_hip_axis",
        knee_ratio=knee_ratio,
        hip_spacing_m=hip_spacing_mm / 1000.0,
        abduction_axis_y_m=abduction_axis_y_mm / 1000.0,
        track_width_m=track_width_mm / 1000.0,
        joint_specs=specs,
        actuator=actuator,
        can_bitrate=bitrate,
        bindings=bindings,
        battery=battery,
        pdb=pdb,
        compute_board=compute_board,
        camera_vendor=camera_vendor,
        camera_location=camera_location,
        imu_primary=imu_primary,
        imu_cross_check=imu_cross_check,
        structure_materials=materials,
        shell_material=shell_material,
        shell_bed_mm=shell_bed,
        shell_plate_mm=shell_plate,
        shell_fit_mm=shell_fit,
        shell_wall_mm=shell_wall,
        shell_covers=shell_covers,
        policy=policy,
        bolt_on=bolt_pairs,
        one_leg_rig=one_leg_rig,
        shared_interfaces=shared,
        head_joints=head_joints,
        head_servos=head_servos,
        head_bus=head_bus,
        head_protocol=head_protocol,
        head_baud=head_baud,
        hardware=hardware,
    )


def _joint_specs(joints: Mapping[str, object]) -> tuple[JointSpec, ...]:
    _exact_keys(joints, JOINT_SUFFIXES, "joints")
    specs: list[JointSpec] = []
    for name in JOINT_SUFFIXES:
        table = joints[name]
        if not isinstance(table, dict):
            raise ContractError(f"joints.{name} must be a table")
        _exact_keys(
            table,
            (
                "axis",
                "range_deg",
                "default_deg",
                "peak_nm",
                "rated_nm",
                "no_load_rad_s_at_nominal_v",
            ),
            f"joints.{name}",
        )
        axis = _floats(table, "axis", f"joints.{name}", 3)
        expected_axis = JOINT_AXES[name]
        for got, want in zip(axis, expected_axis, strict=True):
            if not math.isclose(got, want, rel_tol=0.0, abs_tol=1e-9):
                raise ContractError(f"joints.{name}.axis must be {expected_axis}")
        lower, upper = _floats(table, "range_deg", f"joints.{name}", 2)
        if lower >= upper:
            raise ContractError(f"joints.{name} range must be low to high")
        default = _float(table, "default_deg", f"joints.{name}")
        if not lower <= default <= upper:
            raise ContractError(f"joints.{name} default is outside its range")
        peak = _positive(table, "peak_nm", f"joints.{name}")
        rated = _positive(table, "rated_nm", f"joints.{name}")
        if rated > peak:
            raise ContractError(f"joints.{name} rated torque exceeds peak")
        speed = _positive(table, "no_load_rad_s_at_nominal_v", f"joints.{name}")
        specs.append(
            JointSpec(
                name=name,
                axis=expected_axis,
                lower_deg=lower,
                upper_deg=upper,
                default_deg=default,
                peak_nm=peak,
                rated_nm=rated,
                no_load_rad_s=speed,
            )
        )
    return tuple(specs)


def _check_stand_pose(specs: tuple[JointSpec, ...]) -> None:
    by_name = {spec.name: spec for spec in specs}
    pitch = by_name["hip_pitch"].default_deg
    knee = by_name["knee"].default_deg
    if not math.isclose(pitch * 2.0, knee, rel_tol=0.0, abs_tol=1e-9):
        raise ContractError(
            "standing hip pitch must be half the standing knee flexion"
        )


def _actuator(table: Mapping[str, object]) -> ActuatorSpec:
    _exact_keys(
        table,
        (
            "part",
            "count",
            "one_part_number",
            "mode",
            "peak_nm",
            "rated_nm",
            "mass_kg",
            "supply_min_v",
            "supply_max_v",
            "no_load_rpm_at_48v",
            "price_usd",
            "price_date",
        ),
        "actuator",
    )
    _eq(_string(table, "part", "actuator"), "robstride_rs02", "actuator.part")
    count = _int(table, "count", "actuator")
    _eq(count, 12, "actuator.count")
    _eq(_bool(table, "one_part_number", "actuator"), True, "actuator.one_part_number")
    _eq(_string(table, "mode", "actuator"), "impedance", "actuator.mode")
    peak = _positive(table, "peak_nm", "actuator")
    rated = _positive(table, "rated_nm", "actuator")
    if rated > peak:
        raise ContractError("actuator rated torque exceeds peak")
    supply_min = _positive(table, "supply_min_v", "actuator")
    supply_max = _positive(table, "supply_max_v", "actuator")
    if supply_min >= supply_max:
        raise ContractError("actuator supply range must be low to high")
    return ActuatorSpec(
        part="robstride_rs02",
        count=count,
        mode="impedance",
        peak_nm=peak,
        rated_nm=rated,
        mass_kg=_positive(table, "mass_kg", "actuator"),
        supply_min_v=supply_min,
        supply_max_v=supply_max,
        no_load_rpm_at_48v=_positive(table, "no_load_rpm_at_48v", "actuator"),
        price_usd=_positive(table, "price_usd", "actuator"),
        price_date=_string(table, "price_date", "actuator"),
    )


def _check_joint_actuator(
    specs: tuple[JointSpec, ...],
    actuator: ActuatorSpec,
    knee_ratio: float,
    nominal_v: float,
) -> None:
    hip_speed = actuator.no_load_rpm_at_48v * (2.0 * math.pi / 60.0) * (nominal_v / 48.0)
    for spec in specs:
        if spec.name == "knee":
            peak = actuator.peak_nm * knee_ratio
            rated = actuator.rated_nm * knee_ratio
            speed = hip_speed / knee_ratio
        else:
            peak = actuator.peak_nm
            rated = actuator.rated_nm
            speed = hip_speed
        if not math.isclose(spec.peak_nm, peak, rel_tol=0.0, abs_tol=1e-9):
            raise ContractError(f"joints.{spec.name}.peak_nm does not match the actuator")
        if not math.isclose(spec.rated_nm, rated, rel_tol=0.0, abs_tol=1e-9):
            raise ContractError(f"joints.{spec.name}.rated_nm does not match the actuator")
        if abs(spec.no_load_rad_s - speed) > _SPEED_ABS_TOL_RAD_S:
            raise ContractError(
                f"joints.{spec.name} no-load speed does not match "
                f"{actuator.no_load_rpm_at_48v} rpm at 48 V scaled to {nominal_v} V"
            )


def _buses(
    bus: Mapping[str, object],
    can_ids: Mapping[str, object],
) -> tuple[int, tuple[JointBinding, ...]]:
    _exact_keys(
        bus,
        ("bitrate", "topology", "carries_motor_power", "can0", "can1"),
        "bus",
    )
    bitrate = _int(bus, "bitrate", "bus")
    _eq(bitrate, 1_000_000, "bus.bitrate")
    _eq(_string(bus, "topology", "bus"), "daisy_chain", "bus.topology")
    _eq(_bool(bus, "carries_motor_power", "bus"), False, "bus.carries_motor_power")
    channels: dict[str, tuple[str, ...]] = {}
    for name in ("can0", "can1"):
        channel = bus[name]
        if not isinstance(channel, dict):
            raise ContractError(f"bus.{name} must be a table")
        _exact_keys(channel, ("legs",), f"bus.{name}")
        channels[name] = _strings(channel, "legs", f"bus.{name}")
    _eq(channels["can0"], ("fl", "fr"), "bus.can0.legs")
    _eq(channels["can1"], ("rl", "rr"), "bus.can1.legs")

    _exact_keys(can_ids, LEG_ORDER, "can_ids")
    ids_by_leg: dict[str, tuple[int, ...]] = {}
    seen: set[int] = set()
    for leg in LEG_ORDER:
        values = can_ids[leg]
        if not isinstance(values, list) or len(values) != len(JOINT_SUFFIXES):
            raise ContractError(
                f"can_ids.{leg} must list {len(JOINT_SUFFIXES)} ids"
            )
        parsed: list[int] = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ContractError(f"can_ids.{leg} ids must be positive integers")
            if value in seen:
                raise ContractError(f"duplicate CAN id {value}")
            seen.add(value)
            parsed.append(value)
        ids_by_leg[leg] = tuple(parsed)

    bus_of = {leg: "can0" for leg in channels["can0"]}
    bus_of.update({leg: "can1" for leg in channels["can1"]})
    bindings = tuple(
        JointBinding(
            name=f"{leg}_{suffix}",
            bus=bus_of[leg],
            can_id=ids_by_leg[leg][index],
        )
        for leg in LEG_ORDER
        for index, suffix in enumerate(JOINT_SUFFIXES)
    )
    return bitrate, bindings


def _battery(table: Mapping[str, object]) -> BatterySpec:
    _exact_keys(
        table,
        (
            "chemistry",
            "series_cells",
            "pack",
            "nominal_v",
            "min_v",
            "max_v",
            "capacity_ah",
            "mass_kg",
            "warn_v",
            "trip_v",
        ),
        "battery",
    )
    _eq(_string(table, "chemistry", "battery"), "lipo", "battery.chemistry")
    _eq(_int(table, "series_cells", "battery"), 12, "battery.series_cells")
    _eq(_string(table, "pack", "battery"), "two_6s_in_series", "battery.pack")
    nominal = _positive(table, "nominal_v", "battery")
    minimum = _positive(table, "min_v", "battery")
    maximum = _positive(table, "max_v", "battery")
    warn = _positive(table, "warn_v", "battery")
    trip = _positive(table, "trip_v", "battery")
    if not minimum <= trip < warn < nominal < maximum:
        raise ContractError(
            "battery voltages must run min <= trip < warn < nominal < max"
        )
    return BatterySpec(
        chemistry="lipo",
        series_cells=12,
        pack="two_6s_in_series",
        nominal_v=nominal,
        min_v=minimum,
        max_v=maximum,
        capacity_ah=_positive(table, "capacity_ah", "battery"),
        mass_kg=_positive(table, "mass_kg", "battery"),
        warn_v=warn,
        trip_v=trip,
    )


def _pdb(table: Mapping[str, object]) -> PdbSpec:
    _exact_keys(
        table,
        (
            "name",
            "distributes",
            "motor_power_topology",
            "main_fuse_a",
            "hip_module_fuse_a",
            "logic_power_upstream_of_estop",
        ),
        "pdb",
    )
    _eq(_string(table, "name", "pdb"), "central", "pdb.name")
    _eq(_string(table, "distributes", "pdb"), "motor_power", "pdb.distributes")
    _eq(
        _string(table, "motor_power_topology", "pdb"),
        "central_star",
        "pdb.motor_power_topology",
    )
    main_fuse = _positive(table, "main_fuse_a", "pdb")
    hip_fuse = _positive(table, "hip_module_fuse_a", "pdb")
    if hip_fuse >= main_fuse:
        raise ContractError("pdb hip-module fuse must be below the main fuse")
    _eq(
        _bool(table, "logic_power_upstream_of_estop", "pdb"),
        True,
        "pdb.logic_power_upstream_of_estop",
    )
    return PdbSpec(
        name="central",
        distributes="motor_power",
        motor_power_topology="central_star",
        main_fuse_a=main_fuse,
        hip_module_fuse_a=hip_fuse,
        logic_power_upstream_of_estop=True,
    )


def _compute(table: Mapping[str, object]) -> str:
    _exact_keys(table, ("board", "role"), "compute")
    _eq(
        _string(table, "board", "compute"),
        "jetson_orin_nano_super",
        "compute.board",
    )
    _eq(_string(table, "role", "compute"), "locomotion_host", "compute.role")
    return "jetson_orin_nano_super"


def _camera(table: Mapping[str, object]) -> tuple[str, str]:
    _exact_keys(
        table,
        ("vendor", "kind", "location", "in_locomotion_policy"),
        "camera",
    )
    _eq(_string(table, "vendor", "camera"), "orbbec", "camera.vendor")
    _eq(_string(table, "kind", "camera"), "depth", "camera.kind")
    location = _string(table, "location", "camera")
    _eq(location, "front_visor", "camera.location")
    _eq(
        _bool(table, "in_locomotion_policy", "camera"),
        False,
        "camera.in_locomotion_policy",
    )
    return "orbbec", location


def _imu(table: Mapping[str, object]) -> tuple[str, str]:
    _exact_keys(
        table,
        ("primary", "primary_bus", "mount", "cross_check", "cross_check_role"),
        "imu",
    )
    _eq(_string(table, "primary", "imu"), "lsm6dsv16x", "imu.primary")
    _eq(_string(table, "primary_bus", "imu"), "spi", "imu.primary_bus")
    _eq(_string(table, "mount", "imu"), "torso_com_low_emi", "imu.mount")
    _eq(_string(table, "cross_check", "imu"), "bno085", "imu.cross_check")
    _eq(_string(table, "cross_check_role", "imu"), "footprint", "imu.cross_check_role")
    return "lsm6dsv16x", "bno085"


def _structure(table: Mapping[str, object]) -> tuple[str, ...]:
    _exact_keys(table, ("materials", "role"), "structure")
    materials = _strings(table, "materials", "structure")
    _eq(
        materials,
        ("aluminum", "carbon_fiber", "pa_cf"),
        "structure.materials",
    )
    _eq(_string(table, "role", "structure"), "load_bearing", "structure.role")
    return materials


def _shell(
    table: Mapping[str, object],
) -> tuple[str, tuple[float, float, float], float, float, float, tuple[str, ...]]:
    _exact_keys(
        table,
        (
            "material",
            "bed_mm",
            "plate_mm",
            "fit_mm",
            "wall_mm",
            "covers",
            "load_bearing",
        ),
        "shell",
    )
    _eq(_string(table, "material", "shell"), "petg", "shell.material")
    bed = _floats(table, "bed_mm", "shell", 3)
    expected = (250.0, 210.0, 200.0)
    for got, want in zip(bed, expected, strict=True):
        if not math.isclose(got, want, rel_tol=0.0, abs_tol=1e-9):
            raise ContractError("shell.bed_mm must be 250, 210, 200")
    plate = _positive(table, "plate_mm", "shell")
    _eq(plate, 250.0, "shell.plate_mm")
    fit = _positive(table, "fit_mm", "shell")
    if not 0.2 <= fit <= 0.3:
        raise ContractError("shell.fit_mm must sit between 0.2 and 0.3")
    wall = _positive(table, "wall_mm", "shell")
    if not 2.5 <= wall <= 3.0:
        raise ContractError("shell.wall_mm must sit between 2.5 and 3.0")
    covers = _strings(table, "covers", "shell")
    _eq(covers, ("legs", "bridge", "head"), "shell.covers")
    _eq(_bool(table, "load_bearing", "shell"), False, "shell.load_bearing")
    return "petg", expected, plate, fit, wall, covers


def _policy(table: Mapping[str, object]) -> PolicySpec:
    _exact_keys(
        table,
        ("control_hz", "action", "action_scale_rad", "outside_policy"),
        "policy",
    )
    control_hz = _float(table, "control_hz", "policy")
    _eq(control_hz, 50.0, "policy.control_hz")
    _eq(
        _string(table, "action", "policy"),
        "joint_position_offset",
        "policy.action",
    )
    scale = _positive(table, "action_scale_rad", "policy")
    outside = _strings(table, "outside_policy", "policy")
    _eq(outside, OUTSIDE_POLICY, "policy.outside_policy")
    return PolicySpec(
        control_hz=control_hz,
        action="joint_position_offset",
        action_scale_rad=scale,
        outside_policy=outside,
    )


def _bolt_on(table: Mapping[str, object]) -> tuple[tuple[str, str], ...]:
    _exact_keys(table, ("hip_yaw", "ankle"), "bolt_on")
    _eq(_string(table, "hip_yaw", "bolt_on"), "not_in_v1", "bolt_on.hip_yaw")
    _eq(_string(table, "ankle", "bolt_on"), "not_in_v1", "bolt_on.ankle")
    return (("hip_yaw", "not_in_v1"), ("ankle", "not_in_v1"))


def _bringup(table: Mapping[str, object]) -> str:
    _exact_keys(table, ("one_leg_rig",), "bringup")
    value = _string(table, "one_leg_rig", "bringup")
    _eq(value, "optional", "bringup.one_leg_rig")
    return value


def _interfaces(table: Mapping[str, object]) -> tuple[str, ...]:
    _exact_keys(
        table,
        ("shared_with", "modules", "import_macro_duck"),
        "interfaces",
    )
    _eq(_string(table, "shared_with", "interfaces"), "macro-duck", "interfaces.shared_with")
    modules = _strings(table, "modules", "interfaces")
    _eq(
        modules,
        ("rs02", "pack_12s_socketcan", "jetson_orin_nano_super", "orbbec"),
        "interfaces.modules",
    )
    _eq(
        _bool(table, "import_macro_duck", "interfaces"),
        False,
        "interfaces.import_macro_duck",
    )
    return modules


def _head(
    table: Mapping[str, object],
    joints: Mapping[str, object],
) -> tuple[tuple[HeadJointSpec, ...], tuple[HeadServoSpec, ...], str, str, int]:
    _exact_keys(table, ("bus", "protocol", "baud", "order", "servo"), "head")
    _eq(_string(table, "bus", "head"), "head_uart", "head.bus")
    _eq(_string(table, "protocol", "head"), "feetech_sts_ttl", "head.protocol")
    baud = _int(table, "baud", "head")
    _eq(baud, 1_000_000, "head.baud")
    _eq(_strings(table, "order", "head"), HEAD_JOINT_ORDER, "head.order")
    servo_table = table["servo"]
    if not isinstance(servo_table, dict):
        raise ContractError("head.servo must be a table")
    _exact_keys(servo_table, ("sts3215", "sts3032"), "head.servo")
    servos = (
        _servo(servo_table["sts3215"], "feetech_sts3215", "ST-3215-C018"),
        _servo(servo_table["sts3032"], "feetech_sts3032", "ST-3032-C001"),
    )
    by_part = {item.part: item for item in servos}
    _exact_keys(joints, HEAD_JOINT_ORDER, "head_joints")
    specs: list[HeadJointSpec] = []
    seen_ids: set[int] = set()
    for name in HEAD_JOINT_ORDER:
        item = joints[name]
        if not isinstance(item, dict):
            raise ContractError(f"head_joints.{name} must be a table")
        specs.append(_head_joint(name, item, by_part, seen_ids))
    jaw = specs[-1]
    if jaw.name != "jaw" or not jaw.torque_limited:
        raise ContractError("the jaw must be the torque-limited head joint")
    return tuple(specs), servos, "head_uart", "feetech_sts_ttl", baud


def _servo(table: object, part: str, sku: str) -> HeadServoSpec:
    if not isinstance(table, dict):
        raise ContractError(f"head.servo {part} must be a table")
    where = f"head.servo.{part}"
    _exact_keys(
        table,
        (
            "part",
            "sku",
            "stall_nm",
            "rated_nm",
            "no_load_rad_s",
            "mass_kg",
            "supply_v",
        ),
        where,
    )
    _eq(_string(table, "part", where), part, f"{where}.part")
    _eq(_string(table, "sku", where), sku, f"{where}.sku")
    stall = _positive(table, "stall_nm", where)
    rated = _positive(table, "rated_nm", where)
    if rated >= stall:
        raise ContractError(f"{where} rated torque must be below stall")
    return HeadServoSpec(
        part=part,
        sku=sku,
        stall_nm=stall,
        rated_nm=rated,
        no_load_rad_s=_positive(table, "no_load_rad_s", where),
        mass_kg=_positive(table, "mass_kg", where),
        supply_v=_positive(table, "supply_v", where),
    )


def _head_joint(
    name: str,
    table: Mapping[str, object],
    servos: Mapping[str, HeadServoSpec],
    seen_ids: set[int],
) -> HeadJointSpec:
    keys = (
        "axis",
        "range_deg",
        "default_deg",
        "peak_nm",
        "rated_nm",
        "no_load_rad_s",
        "part",
        "servo_id",
        "torque_limited",
    )
    if name == "jaw":
        keys = keys + ("hold_mass_kg", "lever_m")
    _exact_keys(table, keys, f"head_joints.{name}")
    part = _string(table, "part", f"head_joints.{name}")
    if part not in servos:
        raise ContractError(f"head_joints.{name} part {part} is not on the head bus")
    servo = servos[part]
    axis = _floats(table, "axis", f"head_joints.{name}", 3)
    lower, upper = _floats(table, "range_deg", f"head_joints.{name}", 2)
    if lower >= upper:
        raise ContractError(f"head_joints.{name} range must be low to high")
    default = _float(table, "default_deg", f"head_joints.{name}")
    if not lower <= default <= upper:
        raise ContractError(f"head_joints.{name} default is outside its range")
    peak = _positive(table, "peak_nm", f"head_joints.{name}")
    rated = _positive(table, "rated_nm", f"head_joints.{name}")
    if rated > peak:
        raise ContractError(f"head_joints.{name} rated torque exceeds peak")
    speed = _positive(table, "no_load_rad_s", f"head_joints.{name}")
    limited = _bool(table, "torque_limited", f"head_joints.{name}")
    if limited:
        if name != "jaw":
            raise ContractError("only the jaw is torque-limited")
        hold = _positive(table, "hold_mass_kg", f"head_joints.{name}")
        lever = _positive(table, "lever_m", f"head_joints.{name}")
        expected = hold * 9.80665 * lever
        if abs(rated - expected) > 0.002:
            raise ContractError(
                f"jaw rated torque must be the {hold:.3f} kg hold at {lever:.3f} m"
            )
        if not rated < peak <= servo.stall_nm:
            raise ContractError("jaw torque limit must sit between the hold and stall")
    else:
        if not math.isclose(peak, servo.stall_nm, rel_tol=0.0, abs_tol=1e-3):
            raise ContractError(f"head_joints.{name} peak must match the servo stall")
        if not math.isclose(rated, servo.rated_nm, rel_tol=0.0, abs_tol=1e-3):
            raise ContractError(f"head_joints.{name} rated must match the servo")
    if abs(speed - servo.no_load_rad_s) > 0.02:
        raise ContractError(f"head_joints.{name} speed does not match the servo")
    servo_id = _int(table, "servo_id", f"head_joints.{name}")
    if servo_id in seen_ids or servo_id <= 0:
        raise ContractError(f"head_joints.{name} servo id must be a unique positive integer")
    seen_ids.add(servo_id)
    return HeadJointSpec(
        name=name,
        axis=axis,
        lower_deg=lower,
        upper_deg=upper,
        default_deg=default,
        peak_nm=peak,
        rated_nm=rated,
        no_load_rad_s=speed,
        part=part,
        servo_id=servo_id,
        torque_limited=limited,
    )


def _hardware(table: Mapping[str, object]) -> HardwareFeatures:
    _exact_keys(
        table,
        (
            "estop",
            "estop_cuts",
            "logic_stays_up",
            "charge_port",
            "shore_power",
            "gantry",
            "battery_hatch",
            "antispark",
            "main_fuse_a",
            "motor_branch_fuse_a",
            "debug_cover",
            "cooling",
            "paw_tread",
            "drop_bumpers",
            "inserts",
            "dynamic_joint_nuts",
            "print_wall_mm",
            "shell_fit_mm",
        ),
        "hardware",
    )
    _eq(_string(table, "estop", "hardware"), "rear_top_guarded_latch", "hardware.estop")
    _eq(_string(table, "estop_cuts", "hardware"), "motor_bus", "hardware.estop_cuts")
    _eq(_bool(table, "logic_stays_up", "hardware"), True, "hardware.logic_stays_up")
    _eq(
        _string(table, "charge_port", "hardware"),
        "rear_side_panel",
        "hardware.charge_port",
    )
    _eq(_bool(table, "shore_power", "hardware"), True, "hardware.shore_power")
    _eq(_string(table, "gantry", "hardware"), "dorsal_bolted_loop", "hardware.gantry")
    _eq(
        _string(table, "battery_hatch", "hardware"),
        "quick_access",
        "hardware.battery_hatch",
    )
    _eq(_bool(table, "antispark", "hardware"), True, "hardware.antispark")
    _eq(_float(table, "main_fuse_a", "hardware"), 50.0, "hardware.main_fuse_a")
    _eq(
        _float(table, "motor_branch_fuse_a", "hardware"),
        30.0,
        "hardware.motor_branch_fuse_a",
    )
    _eq(
        _string(table, "debug_cover", "hardware"),
        "usb_c_ethernet_can",
        "hardware.debug_cover",
    )
    _eq(
        _string(table, "cooling", "hardware"),
        "jetson_pdb_intake_exhaust",
        "hardware.cooling",
    )
    _eq(_string(table, "paw_tread", "hardware"), "tpu", "hardware.paw_tread")
    _eq(
        _string(table, "drop_bumpers", "hardware"),
        "tpu_replaceable",
        "hardware.drop_bumpers",
    )
    inserts = _strings(table, "inserts", "hardware")
    _eq(inserts, ("M3", "M4"), "hardware.inserts")
    _eq(
        _string(table, "dynamic_joint_nuts", "hardware"),
        "nylon_lock",
        "hardware.dynamic_joint_nuts",
    )
    walls = _floats(table, "print_wall_mm", "hardware", 2)
    if not math.isclose(walls[0], 2.5, abs_tol=1e-9) or not math.isclose(
        walls[1], 3.0, abs_tol=1e-9
    ):
        raise ContractError("hardware.print_wall_mm must be 2.5, 3.0")
    fit = _floats(table, "shell_fit_mm", "hardware", 2)
    if not math.isclose(fit[0], 0.2, abs_tol=1e-9) or not math.isclose(
        fit[1], 0.3, abs_tol=1e-9
    ):
        raise ContractError("hardware.shell_fit_mm must be 0.2, 0.3")
    return HardwareFeatures(
        estop="rear_top_guarded_latch",
        estop_cuts="motor_bus",
        logic_stays_up=True,
        charge_port="rear_side_panel",
        shore_power=True,
        gantry="dorsal_bolted_loop",
        battery_hatch="quick_access",
        antispark=True,
        debug_cover="usb_c_ethernet_can",
        cooling="jetson_pdb_intake_exhaust",
        paw_tread="tpu",
        drop_bumpers="tpu_replaceable",
        inserts=inserts,
        dynamic_joint_nuts="nylon_lock",
        print_wall_mm=(2.5, 3.0),
        shell_fit_mm=(0.2, 0.3),
    )


def _table(data: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = data[key]
    if not isinstance(value, dict):
        raise ContractError(f"[{key}] must be a table")
    return value


def _exact_keys(table: Mapping[str, object], keys: tuple[str, ...], where: str) -> None:
    found = set(table)
    expected = set(keys)
    missing = sorted(expected - found)
    extra = sorted(found - expected)
    if missing or extra:
        raise ContractError(f"{where} missing {missing}, extra {extra}")


def _eq(actual: object, expected: object, where: str) -> None:
    if actual != expected:
        raise ContractError(f"{where} must be {expected!r}, got {actual!r}")


def _string(table: Mapping[str, object], key: str, where: str) -> str:
    value = table[key]
    if not isinstance(value, str) or not value:
        raise ContractError(f"{where}.{key} must be a non-empty string")
    return value


def _bool(table: Mapping[str, object], key: str, where: str) -> bool:
    value = table[key]
    if not isinstance(value, bool):
        raise ContractError(f"{where}.{key} must be a boolean")
    return value


def _float(table: Mapping[str, object], key: str, where: str) -> float:
    value = table[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{where}.{key} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ContractError(f"{where}.{key} must be finite")
    return number


def _positive(table: Mapping[str, object], key: str, where: str) -> float:
    number = _float(table, key, where)
    if number <= 0:
        raise ContractError(f"{where}.{key} must be positive")
    return number


def _int(table: Mapping[str, object], key: str, where: str) -> int:
    value = table[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{where}.{key} must be an integer")
    return value


def _strings(table: Mapping[str, object], key: str, where: str) -> tuple[str, ...]:
    value = table[key]
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item for item in value)
    ):
        raise ContractError(f"{where}.{key} must be a non-empty list of strings")
    return tuple(value)


def _floats(
    table: Mapping[str, object],
    key: str,
    where: str,
    size: int,
) -> tuple[float, ...]:
    value = table[key]
    if not isinstance(value, list) or len(value) != size:
        raise ContractError(f"{where}.{key} must be {size} numbers")
    numbers: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ContractError(f"{where}.{key} must be {size} numbers")
        number = float(item)
        if not math.isfinite(number):
            raise ContractError(f"{where}.{key} must be finite")
        numbers.append(number)
    return tuple(numbers)
