# SPDX-License-Identifier: Apache-2.0

"""Quasi-static leg torque and thermal margin.

A trot is a half-sine vertical load on one diagonal pair. The pair force has
mean m*g, so its peak is (pi/2)*m*g and each foot peaks at (pi/4)*m*g. With a
50 percent duty the RMS of that half-sine is half its peak, and joint torque
tracks the foot force. Pushes (crouch, stand-up, and a single-foot catch) use
the same Jacobian with a larger force and a 90 percent peak gate. The jaw
payload is mass on the jaw link. This is a CPU audit, not a training run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
from macrodog_contract import load_robot

from macrodog_sim.paths import SCENE_XML

G = 9.80665
# Pair peak / mean for a half-sine, and the per-foot share of that pair.
PAIR_PEAK_OVER_MEAN = math.pi / 2.0
FOOT_SHARE = 0.5
# RMS / peak for a half-sine that is zero over the other half of the cycle.
RMS_OVER_PEAK = 0.5
TROT_FRACTION = 0.70
PUSH_FRACTION = 0.90
JAW_PAYLOAD_KG = 0.25


@dataclass(frozen=True)
class JointMargin:
    name: str
    peak_nm: float
    rms_nm: float
    actuator_peak_nm: float
    actuator_rated_nm: float

    @property
    def peak_fraction(self) -> float:
        return self.peak_nm / self.actuator_peak_nm

    @property
    def rms_fraction(self) -> float:
        return self.rms_nm / self.actuator_rated_nm

    @property
    def thermal_margin(self) -> float:
        return 1.0 - self.rms_fraction**2


def _skew(vector: np.ndarray) -> np.ndarray:
    rx, ry, rz = vector
    return np.array([[0.0, -rz, ry], [rz, 0.0, -rx], [-ry, rx, 0.0]])


def support_forces(points: np.ndarray, com: np.ndarray, total_fz: float) -> np.ndarray:
    """Foot forces whose sum and moment about ``com`` match an upward load."""

    count = points.shape[0]
    matrix = np.zeros((6, 3 * count))
    target = np.zeros(6)
    target[2] = total_fz
    for index, point in enumerate(points):
        matrix[0:3, 3 * index : 3 * index + 3] = np.eye(3)
        matrix[3:6, 3 * index : 3 * index + 3] = _skew(point - com)
    forces, *_ = np.linalg.lstsq(matrix, target, rcond=None)
    return forces.reshape(count, 3)


def _pose(model: mujoco.MjModel, data: mujoco.MjData, key: str) -> None:
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, key)
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    data.qvel[:] = 0.0
    data.qacc[:] = 0.0


def _mass_and_com(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[float, np.ndarray]:
    mujoco.mj_forward(model, data)
    mass = float(np.sum(model.body_mass))
    com = np.zeros(3)
    for body_id in range(1, model.nbody):
        com += model.body_mass[body_id] * data.xipos[body_id]
    return mass, com / mass


def _joint_dof(model: mujoco.MjModel, name: str) -> int:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    return int(model.jnt_dofadr[joint_id])


def holding_torques(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    foot_names: tuple[str, ...],
    foot_force_z: float,
    joint_names: tuple[str, ...],
) -> np.ndarray:
    """Joint torque while the named feet carry ``foot_force_z`` each.

    ``tau = qfrc_bias - J^T f``. Gravity is the bias. ``J^T f`` is the torque
    the ground reaction applies, so the actuator has to make up the difference
    to keep the joint acceleration at zero. A peak above weight leaves a root
    residual, which is the upward acceleration of that half-sine peak.
    """

    _, com = _mass_and_com(model, data)
    points = []
    site_ids = []
    for name in foot_names:
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{name}_foot_site")
        site_ids.append(site_id)
        points.append(data.site_xpos[site_id].copy())
    forces = support_forces(np.array(points), com, foot_force_z * len(foot_names))
    nv = model.nv
    jacp = np.zeros((3, nv))
    jacr = np.zeros((3, nv))
    applied = np.zeros(nv)
    for site_id, force in zip(site_ids, forces, strict=True):
        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        applied += jacp.T @ force
    dofs = [_joint_dof(model, name) for name in joint_names]
    return data.qfrc_bias[dofs] - applied[dofs]


def _with_jaw_payload(model: mujoco.MjModel, payload_kg: float) -> None:
    if payload_kg == 0.0:
        return
    jaw = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "jaw")
    model.body_mass[jaw] += payload_kg


def root_com(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Centre of mass in the root (hip_front) frame at the current pose."""

    _, com = _mass_and_com(model, data)
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hip_front")
    relative = com - data.xpos[root]
    return data.xmat[root].reshape(3, 3).T @ relative


def audit(*, payload_kg: float = 0.0) -> dict[str, list[JointMargin]]:
    robot = load_robot()
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    _with_jaw_payload(model, payload_kg)
    data = mujoco.MjData(model)
    names = robot.joint_names
    rated = np.array([robot.joint_spec(name.split("_", 1)[1]).rated_nm for name in names])
    peak_limit = np.array([robot.joint_spec(name.split("_", 1)[1]).peak_nm for name in names])

    def margins(label_peak: np.ndarray, *, rms_scale: float) -> list[JointMargin]:
        rms = np.abs(label_peak) * rms_scale
        return [
            JointMargin(
                name=name,
                peak_nm=float(abs(label_peak[index])),
                rms_nm=float(rms[index]),
                actuator_peak_nm=float(peak_limit[index]),
                actuator_rated_nm=float(rated[index]),
            )
            for index, name in enumerate(names)
        ]

    _pose(model, data, "home")
    mass, _ = _mass_and_com(model, data)
    trot_foot = PAIR_PEAK_OVER_MEAN * FOOT_SHARE * mass * G
    diagonals = (("fl", "rr"), ("fr", "rl"))
    trot = np.zeros(len(names))
    for pair in diagonals:
        torques = np.abs(holding_torques(model, data, pair, trot_foot, names))
        trot = np.maximum(trot, torques)

    _pose(model, data, "crouch")
    mass, _ = _mass_and_com(model, data)
    crouch_foot = PAIR_PEAK_OVER_MEAN * FOOT_SHARE * mass * G
    crouch = np.zeros(len(names))
    for pair in diagonals:
        torques = np.abs(holding_torques(model, data, pair, crouch_foot, names))
        crouch = np.maximum(crouch, torques)

    # Stand-up is the same diagonal pair, from the crouch, with a 0.5 g rise
    # on top of weight. One-foot (pi/2)*m*g is reported separately: it is the
    # stumble catch, and the next RobStride (RS03, 880 g) would break the
    # 10.5 kg cap if all twelve RS02s were replaced.
    standup_foot = crouch_foot * 1.5
    standup = np.zeros(len(names))
    for pair in diagonals:
        torques = np.abs(holding_torques(model, data, pair, standup_foot, names))
        standup = np.maximum(standup, torques)
    stumble_foot = PAIR_PEAK_OVER_MEAN * mass * G
    stumble = np.zeros(len(names))
    for foot in ("fl", "fr", "rl", "rr"):
        torques = np.abs(holding_torques(model, data, (foot,), stumble_foot, names))
        stumble = np.maximum(stumble, torques)

    return {
        "trot": margins(trot, rms_scale=RMS_OVER_PEAK),
        "crouch": margins(crouch, rms_scale=RMS_OVER_PEAK),
        "stand_up": margins(standup, rms_scale=RMS_OVER_PEAK),
        "single_foot": margins(stumble, rms_scale=RMS_OVER_PEAK),
    }


def failures(rows: dict[str, list[JointMargin]]) -> list[str]:
    """Steady trot is the 70 percent gate. Crouch and stand-up are pushes."""

    problems: list[str] = []
    for row in rows["trot"]:
        if row.rms_fraction > TROT_FRACTION + 1e-9:
            problems.append(f"trot {row.name} rms {row.rms_fraction:.3f} > {TROT_FRACTION}")
        if row.peak_fraction > TROT_FRACTION + 1e-9:
            problems.append(f"trot {row.name} peak {row.peak_fraction:.3f} > {TROT_FRACTION}")
    for label in ("crouch", "stand_up"):
        for row in rows[label]:
            if row.peak_fraction > PUSH_FRACTION + 1e-9:
                problems.append(f"{label} {row.name} peak {row.peak_fraction:.3f} > {PUSH_FRACTION}")
    return problems


def assembled_mass_and_com() -> tuple[float, np.ndarray]:
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)
    _pose(model, data, "home")
    mass, _ = _mass_and_com(model, data)
    return mass, root_com(model, data)


def main() -> int:
    mass, com = assembled_mass_and_com()
    print(f"mass_kg {mass:.4f} com_root_m {com[0]:.4f} {com[1]:.4f} {com[2]:.4f}")
    for payload in (0.0, JAW_PAYLOAD_KG):
        rows = audit(payload_kg=payload)
        print(f"payload_kg {payload}")
        for label, joints in rows.items():
            print(f"  {label}")
            for row in joints:
                print(
                    f"    {row.name:20} peak {row.peak_nm:6.2f} Nm ({row.peak_fraction:5.1%}) "
                    f"rms {row.rms_nm:6.2f} ({row.rms_fraction:5.1%}) "
                    f"thermal {row.thermal_margin:5.1%}"
                )
        print("  failures", failures(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
