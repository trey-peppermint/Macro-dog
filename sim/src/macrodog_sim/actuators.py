# SPDX-License-Identifier: Apache-2.0

"""Gains, friction, and the rotor-inertia estimate in ``actuators.yaml``."""

from __future__ import annotations

from dataclasses import dataclass

from macrodog_contract import RobotParams

from macrodog_sim.model.description import Joint
from macrodog_sim.model.kinematics import knee_mujoco_axis
from macrodog_sim.paths import ACTUATORS_YAML
from macrodog_sim.yaml_lite import loads


@dataclass(frozen=True)
class ActuatorSim:
    gear_ratio: float
    rotor_inertia_kg_m2: float
    delay_s: tuple[float, float]
    kp: dict[str, float]
    kd: dict[str, float]
    frictionloss_nm: dict[str, float]
    damping: dict[str, float]

    def armature(self, suffix: str, knee_ratio: float) -> float:
        """Reflected inertia at the joint. The knee ratio squares into this."""

        ratio = self.gear_ratio * (knee_ratio if suffix == "knee" else 1.0)
        return self.rotor_inertia_kg_m2 * ratio * ratio


def load_actuators() -> ActuatorSim:
    raw = loads(ACTUATORS_YAML.read_text(encoding="utf-8"))
    delay = raw["delay_s"]
    return ActuatorSim(
        gear_ratio=float(raw["gear_ratio"]),
        rotor_inertia_kg_m2=float(raw["rotor_inertia_kg_m2"]),
        delay_s=(float(delay[0]), float(delay[1])),
        kp={key: float(value) for key, value in raw["kp"].items()},
        kd={key: float(value) for key, value in raw["kd"].items()},
        frictionloss_nm={
            key: float(value) for key, value in raw["frictionloss_nm"].items()
        },
        damping={key: float(value) for key, value in raw["damping"].items()},
    )


def head_joint_for(robot: RobotParams, actuators: ActuatorSim, name: str) -> Joint:
    """Head-bus servo. Not an RS02, and not geared by the knee belt."""

    spec = robot.head_joint_spec(name)
    return Joint(
        name=name,
        suffix=name,
        axis=spec.axis,
        lower=spec.lower_rad,
        upper=spec.upper_rad,
        default=spec.default_rad,
        peak_nm=spec.peak_nm,
        rated_nm=spec.rated_nm,
        speed=spec.no_load_rad_s,
        armature=actuators.rotor_inertia_kg_m2,
        damping=actuators.damping[name],
        frictionloss=actuators.frictionloss_nm[name],
        kp=actuators.kp[name],
        kd=actuators.kd[name],
    )


def joint_for(robot: RobotParams, actuators: ActuatorSim, name: str) -> Joint:
    suffix = name.split("_", 1)[1]
    spec = robot.joint_spec(suffix)
    axis = knee_mujoco_axis() if suffix == "knee" else spec.axis
    return Joint(
        name=name,
        suffix=suffix,
        axis=axis,
        lower=spec.lower_rad,
        upper=spec.upper_rad,
        default=spec.default_rad,
        peak_nm=spec.peak_nm,
        rated_nm=spec.rated_nm,
        speed=spec.no_load_rad_s,
        armature=actuators.armature(suffix, robot.knee_ratio),
        damping=actuators.damping[suffix],
        frictionloss=actuators.frictionloss_nm[suffix],
        kp=actuators.kp[suffix],
        kd=actuators.kd[suffix],
    )
