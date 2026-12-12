# SPDX-License-Identifier: Apache-2.0

"""Load runtime TOML. Joint ranges and CAN ids are not accepted here."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

_FORBIDDEN = {
    "range_deg",
    "range_rad",
    "flexion_range_deg",
    "lower_rad",
    "upper_rad",
    "lower_deg",
    "upper_deg",
    "can_id",
    "can_ids",
    "knee_ratio",
    "peak_nm",
    "rated_nm",
    "default_deg",
    "default_rad",
    "action_scale_rad",
    "control_hz",
}


class ConfigError(ValueError):
    """A runtime TOML file is missing or contradicts params/robot.toml."""


@dataclass(frozen=True)
class HardwareConfig:
    board: str
    control_core: int
    power_i2c_bus: int
    power_i2c_address: int
    power_shunt_ohm: float
    imu_spi_device: str
    imu_spi_hz: int
    imu_mount_quat: tuple[float, float, float, float]
    imu_fusion: str
    bno_i2c_bus: int
    bno_i2c_address: int
    bno_enabled: bool
    bno_max_disagreement_rad: float
    camera_kind: str
    camera_mount: str
    camera_device: str
    gamepad_device: str
    can_interface: dict[str, str]
    signs: dict[str, int]
    zeros: dict[str, float]


@dataclass(frozen=True)
class SafetyConfig:
    soft_margin_rad: float
    tilt_rad: float
    speed_trip_factor: float
    max_target_rate_rad_s: float
    action_sanity_abs: float
    action_clip: float
    overcurrent_a: float
    overcurrent_hold_s: float
    torque_constant_nm_per_a: float
    pack_trip_a: float
    temp_warn_c: float
    temp_trip_c: float
    actuator_timeout_ticks: int
    imu_timeout_ticks: int
    teleop_zero_s: float
    teleop_stand_s: float
    late_tick_s: float
    consecutive_late_ticks: int
    fatal_overrun_s: float
    watchdog_timeout_s: float
    damping_kd: float
    fault_damp_ticks: int
    stand_duration_s: float
    stand_kp: float
    stand_kd: float
    stand_arrive_tol_rad: float
    policy_kp: float
    policy_kd: float
    walk_ramp_s: float
    max_kp: float
    max_kd: float
    calibrate_kp: float
    calibrate_kd: float
    calibrate_jog_rad: float
    calibrate_ticks: int
    sit_knee_extra_rad: float
    sit_hip_pitch_extra_rad: float
    still_gyro_rad_s: float
    still_joint_rad_s: float
    still_hold_s: float
    gait_hz: dict[str, float]


@dataclass(frozen=True)
class RuntimeConfig:
    mode: str
    policy_path: str
    model_path: str
    log_dir: str
    lockstep: bool
    sim_substeps: int


def default_config_dir() -> Path:
    """``runtime/config`` next to this source tree."""

    return Path(__file__).resolve().parents[2] / "config"


def load_hardware(path: Path) -> HardwareConfig:
    data = _load_toml(path)
    _reject_forbidden(data, path.name)
    compute = _table(data, "compute", path.name)
    power = _table(data, "power", path.name)
    imu = _table(data, "imu", path.name)
    primary = _table(imu, "primary", "imu")
    cross = _table(imu, "crosscheck", "imu")
    camera = _table(data, "camera", path.name)
    teleop = _table(data, "teleop", path.name)
    socketcan = _table(data, "socketcan", path.name)
    if _string(compute, "board", "compute") != "jetson_orin_nano_super":
        raise ConfigError("compute.board must be jetson_orin_nano_super")
    if _string(primary, "kind", "imu.primary") != "lsm6dsv16x":
        raise ConfigError("imu.primary.kind must be lsm6dsv16x")
    if _string(cross, "kind", "imu.crosscheck") != "bno085":
        raise ConfigError("imu.crosscheck.kind must be bno085")
    if _string(camera, "kind", "camera") != "orbbec":
        raise ConfigError("camera.kind must be orbbec")
    if _string(camera, "mount", "camera") != "front_visor":
        raise ConfigError("camera.mount must be front_visor")
    quat = tuple(float(v) for v in _seq(primary, "mount_quat_wxyz", "imu.primary", 4))
    signs: dict[str, int] = {}
    zeros: dict[str, float] = {}
    joints = data.get("joint", {})
    if joints:
        if not isinstance(joints, dict):
            raise ConfigError("[joint] must be a table of per-joint sign and zero")
        for name, table in joints.items():
            if not isinstance(table, dict):
                raise ConfigError(f"joint.{name} must be a table")
            extra = set(table) - {"sign", "zero_offset_rad"}
            if extra:
                raise ConfigError(f"joint.{name} only allows sign and zero_offset_rad")
            sign = int(table.get("sign", 1))
            if sign not in (1, -1):
                raise ConfigError(f"joint.{name} sign must be 1 or -1")
            signs[name] = sign
            zeros[name] = float(table.get("zero_offset_rad", 0.0))
    interfaces: dict[str, str] = {}
    for name, table in socketcan.items():
        if not isinstance(table, dict):
            raise ConfigError(f"socketcan.{name} must be a table")
        extra = set(table) - {"interface"}
        if extra:
            raise ConfigError(f"socketcan.{name} only sets the OS interface name")
        interfaces[name] = _string(table, "interface", f"socketcan.{name}")
    return HardwareConfig(
        board="jetson_orin_nano_super",
        control_core=int(compute["control_core"]),
        power_i2c_bus=int(power["i2c_bus"]),
        power_i2c_address=int(power["i2c_address"]),
        power_shunt_ohm=float(power["shunt_ohm"]),
        imu_spi_device=_string(primary, "spi_device", "imu.primary"),
        imu_spi_hz=int(primary["spi_hz"]),
        imu_mount_quat=(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
        imu_fusion=_string(primary, "fusion", "imu.primary"),
        bno_i2c_bus=int(cross["i2c_bus"]),
        bno_i2c_address=int(cross["i2c_address"]),
        bno_enabled=bool(cross["enabled"]),
        bno_max_disagreement_rad=float(cross["max_disagreement_rad"]),
        camera_kind="orbbec",
        camera_mount="front_visor",
        camera_device=str(camera.get("device", "")),
        gamepad_device=str(teleop.get("gamepad", "")),
        can_interface=interfaces,
        signs=signs,
        zeros=zeros,
    )


def load_safety(path: Path) -> SafetyConfig:
    data = _load_toml(path)
    _reject_forbidden(data, path.name)
    current = _table(data, "over_current", path.name)
    temp = _table(data, "over_temperature", path.name)
    comms = _table(data, "comms", path.name)
    teleop = _table(data, "teleop", path.name)
    loop = _table(data, "loop", path.name)
    watchdog = _table(data, "watchdog", path.name)
    damping = _table(data, "damping", path.name)
    stand = _table(data, "stand", path.name)
    gains = _table(data, "policy_gains", path.name)
    calibrate = _table(data, "calibrate", path.name)
    sit = _table(data, "sit", path.name)
    still = _table(data, "still", path.name)
    gait = _table(data, "gait", path.name)
    return SafetyConfig(
        soft_margin_rad=float(data["soft_margin_rad"]),
        tilt_rad=float(data["tilt_rad"]),
        speed_trip_factor=float(data["speed_trip_factor"]),
        max_target_rate_rad_s=float(data["max_target_rate_rad_s"]),
        action_sanity_abs=float(data["action_sanity_abs"]),
        action_clip=float(data["action_clip"]),
        overcurrent_a=float(current["limit_a"]),
        overcurrent_hold_s=float(current["hold_s"]),
        torque_constant_nm_per_a=float(current["torque_constant_nm_per_a"]),
        pack_trip_a=float(current["pack_trip_a"]),
        temp_warn_c=float(temp["warn_c"]),
        temp_trip_c=float(temp["trip_c"]),
        actuator_timeout_ticks=int(comms["actuator_timeout_ticks"]),
        imu_timeout_ticks=int(comms["imu_timeout_ticks"]),
        teleop_zero_s=float(teleop["zero_velocity_s"]),
        teleop_stand_s=float(teleop["stand_s"]),
        late_tick_s=float(loop["late_tick_s"]),
        consecutive_late_ticks=int(loop["consecutive_late_ticks"]),
        fatal_overrun_s=float(loop["fatal_overrun_s"]),
        watchdog_timeout_s=float(watchdog["timeout_s"]),
        damping_kd=float(damping["kd"]),
        fault_damp_ticks=int(damping["fault_ticks"]),
        stand_duration_s=float(stand["duration_s"]),
        stand_kp=float(stand["kp"]),
        stand_kd=float(stand["kd"]),
        stand_arrive_tol_rad=float(stand["arrive_tol_rad"]),
        policy_kp=float(gains["kp"]),
        policy_kd=float(gains["kd"]),
        walk_ramp_s=float(gains["walk_ramp_s"]),
        max_kp=float(gains["max_kp"]),
        max_kd=float(gains["max_kd"]),
        calibrate_kp=float(calibrate["kp"]),
        calibrate_kd=float(calibrate["kd"]),
        calibrate_jog_rad=float(calibrate["jog_rad"]),
        calibrate_ticks=int(calibrate["ticks_per_joint"]),
        sit_knee_extra_rad=float(sit["knee_extra_rad"]),
        sit_hip_pitch_extra_rad=float(sit["hip_pitch_extra_rad"]),
        still_gyro_rad_s=float(still["gyro_rad_s"]),
        still_joint_rad_s=float(still["joint_rad_s"]),
        still_hold_s=float(still["hold_s"]),
        gait_hz={key: float(value) for key, value in gait.items()},
    )


def load_runtime(path: Path) -> RuntimeConfig:
    data = _load_toml(path)
    _reject_forbidden(data, path.name)
    mode = _string(data, "mode", path.name)
    if mode not in ("hw", "mock", "sim"):
        raise ConfigError("mode must be hw, mock, or sim")
    return RuntimeConfig(
        mode=mode,
        policy_path=str(data.get("policy_path", "")),
        model_path=str(data.get("model_path", "")),
        log_dir=str(data.get("log_dir", "")),
        lockstep=bool(data.get("lockstep", True)),
        sim_substeps=int(data.get("sim_substeps", 4)),
    )


def load_config_dir(directory: Path | None = None) -> tuple[HardwareConfig, SafetyConfig, RuntimeConfig]:
    folder = directory if directory is not None else default_config_dir()
    return (
        load_hardware(folder / "hardware.toml"),
        load_safety(folder / "safety.toml"),
        load_runtime(folder / "runtime.toml"),
    )


def _load_toml(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise ConfigError(f"missing config file: {path}")
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path.name} is not valid TOML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path.name} must be a TOML table")
    return data


def _reject_forbidden(data: dict[str, object], where: str) -> None:
    found = sorted(_walk_keys(data) & _FORBIDDEN)
    if found:
        raise ConfigError(
            f"{where} must not define {found}; those values live in params/robot.toml"
        )


def _walk_keys(value: object) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            found.add(str(key))
            found |= _walk_keys(item)
    return found


def _table(data: dict[str, object], key: str, where: str) -> dict[str, object]:
    value = data.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"{where} [{key}] must be a table")
    return value


def _string(data: dict[str, object], key: str, where: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{where}.{key} must be a non-empty string")
    return value


def _seq(data: dict[str, object], key: str, where: str, size: int) -> list[object]:
    value = data.get(key)
    if not isinstance(value, list) or len(value) != size:
        raise ConfigError(f"{where}.{key} must be {size} numbers")
    return value
