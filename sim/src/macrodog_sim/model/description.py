# SPDX-License-Identifier: Apache-2.0

"""In-memory robot. Joint frames come from the contract; inertias can be overlaid."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Inertial:
    mass: float
    com: tuple[float, float, float]
    inertia: tuple[float, float, float, float, float, float]


@dataclass
class Geom:
    name: str
    shape: str
    size: tuple[float, ...]
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    fromto: tuple[float, float, float, float, float, float] | None = None
    role: str = "structure"
    rgba: tuple[float, float, float, float] = (0.55, 0.58, 0.6, 1.0)


@dataclass
class Joint:
    name: str
    suffix: str
    axis: tuple[float, float, float]
    lower: float
    upper: float
    default: float
    peak_nm: float
    rated_nm: float
    speed: float
    armature: float
    damping: float
    frictionloss: float
    kp: float
    kd: float


@dataclass
class Body:
    name: str
    parent: str | None
    pos: tuple[float, float, float]
    inertial: Inertial
    joint: Joint | None = None
    geoms: list[Geom] = field(default_factory=list)


@dataclass
class Shell:
    name: str
    link: str
    covers: str
    mass: float
    com: tuple[float, float, float]
    inertia: tuple[float, float, float, float, float, float] | None = None
    included_in_link_inertial: bool = False


@dataclass
class RobotModel:
    bodies: dict[str, Body]
    shells: list[Shell]
    source: str
    mass_nominal_kg: float
    assembled_mass_kg: float | None = None
    shell_mass_kg: float = 0.0
    # True when ``shell_mass_kg`` is already inside the link inertias.
    shell_mass_included: bool = False

    @property
    def body_order(self) -> list[str]:
        return list(self.bodies)
