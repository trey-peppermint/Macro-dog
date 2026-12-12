# SPDX-License-Identifier: Apache-2.0

"""Observation and action layout shared by the sim and the runtime.

Version 2 is 17 prefix values, three blocks for the 12 locomotion joints,
and three blocks for the head-bus joints (position, velocity, target).
The action vector stays the 12 leg joints. Callers compute each observation
term. This module only places those terms and turns an action into joint
position targets.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from macrodog_contract.errors import ContractError

LAYOUT_VERSION = 2
OBS_PREFIX_SIZE = 17
GAIT_NAMES = ("stand", "walk", "trot", "gallop")

_PREFIX: tuple[tuple[str, int, str, str], ...] = (
    (
        "base_ang_vel",
        3,
        "rad/s",
        "IMU angular velocity in the base frame.",
    ),
    (
        "projected_gravity",
        3,
        "1",
        "Unit gravity in the base frame. [0, 0, -1] when upright.",
    ),
    (
        "velocity_cmd",
        3,
        "m/s, m/s, rad/s",
        "Forward velocity, lateral velocity, and yaw rate.",
    ),
    (
        "pose_cmd",
        2,
        "m, rad",
        "Body height offset and body pitch.",
    ),
    (
        "gait_cmd",
        4,
        "1",
        "One-hot gait command: stand, walk, trot, gallop.",
    ),
    (
        "gait_clock",
        2,
        "1",
        "sin(2π phase), cos(2π phase). Both are 0 in stand.",
    ),
)


@dataclass(frozen=True)
class LayoutTerm:
    """One named block inside the flat observation vector."""

    name: str
    start: int
    size: int
    unit: str
    definition: str

    @property
    def stop(self) -> int:
        return self.start + self.size

    @property
    def slice(self) -> slice:
        return slice(self.start, self.stop)


@dataclass(frozen=True)
class ObservationLayout:
    """Versioned observation vector. Joint blocks follow ``joint_names``."""

    version: int
    control_hz: float
    joint_names: tuple[str, ...]
    terms: tuple[LayoutTerm, ...]

    @property
    def size(self) -> int:
        if not self.terms:
            return 0
        return self.terms[-1].stop

    @property
    def period_s(self) -> float:
        return 1.0 / self.control_hz

    def term(self, name: str) -> LayoutTerm:
        for item in self.terms:
            if item.name == name:
                return item
        raise ContractError(f"unknown observation term {name!r}")


@dataclass(frozen=True)
class ActionLayout:
    """Joint-position-offset action. One value per joint, in joint order.

    Targets are radians at the joint. The knee drive ratio is not applied
    here; the runtime joint map applies it when it builds an actuator command.
    """

    version: int
    joint_names: tuple[str, ...]
    scale_rad: float
    meaning: str

    @property
    def size(self) -> int:
        return len(self.joint_names)


def observation_layout(
    joint_names: Sequence[str],
    *,
    control_hz: float,
    head_joint_names: Sequence[str] = (),
) -> ObservationLayout:
    """Build the observation layout for the leg joints and the head bus.

    ``joint_names`` are the locomotion joints. ``head_joint_names`` are
    sensed and targeted, and they are not action outputs. An empty head
    list is only for a caller that has not loaded the robot.
    """

    names = _joint_names(joint_names)
    heads = _optional_names(head_joint_names, "head joint names")
    if set(names) & set(heads):
        raise ContractError("head joints must not also be locomotion joints")
    _control_hz(control_hz)
    n_joints = len(names)
    terms: list[LayoutTerm] = []
    cursor = 0
    for name, size, unit, definition in _PREFIX:
        terms.append(LayoutTerm(name, cursor, size, unit, definition))
        cursor += size
    if cursor != OBS_PREFIX_SIZE:
        raise ContractError("observation prefix is not 17 values")
    joint_blocks = (
        (
            "joint_pos",
            n_joints,
            "rad",
            "Joint position minus the default pose, in joint order.",
        ),
        (
            "joint_vel",
            n_joints,
            "rad/s",
            "Joint velocity in joint order.",
        ),
        (
            "last_action",
            n_joints,
            "1",
            "Previous raw action. Zeros on the first tick.",
        ),
    )
    if heads:
        n_head = len(heads)
        joint_blocks = joint_blocks + (
            (
                "head_joint_pos",
                n_head,
                "rad",
                "Head-bus position minus the default pose. Not a leg action.",
            ),
            (
                "head_joint_vel",
                n_head,
                "rad/s",
                "Head-bus velocity.",
            ),
            (
                "head_joint_target",
                n_head,
                "rad",
                "Head-bus position target minus the default pose.",
            ),
        )
    for name, size, unit, definition in joint_blocks:
        terms.append(LayoutTerm(name, cursor, size, unit, definition))
        cursor += size
    expected = OBS_PREFIX_SIZE + 3 * n_joints + (3 * len(heads) if heads else 0)
    if cursor != expected:
        raise ContractError(
            f"observation size {cursor} does not match {expected}"
        )
    return ObservationLayout(
        version=LAYOUT_VERSION,
        control_hz=float(control_hz),
        joint_names=names,
        terms=tuple(terms),
    )


def action_layout(
    joint_names: Sequence[str],
    *,
    scale_rad: float,
) -> ActionLayout:
    """Build the version-1 action layout for these joints."""

    names = _joint_names(joint_names)
    scale = _positive_finite(scale_rad, "action scale")
    return ActionLayout(
        version=LAYOUT_VERSION,
        joint_names=names,
        scale_rad=scale,
        meaning=(
            "Joint position offset in radians at the joint. "
            "target = clamp(default + scale * clip(action), joint limits)."
        ),
    )


def assemble_observation(
    terms: dict[str, Sequence[object]],
    layout: ObservationLayout,
) -> tuple[float, ...]:
    """Place named term vectors into the flat observation.

    ``terms`` must contain every layout term and no others. Each value is
    already in the units the layout describes. Sim and runtime both call
    this so a missing or reordered term fails in one place.
    """

    expected = {item.name for item in layout.terms}
    found = set(terms)
    if found != expected:
        missing = sorted(expected - found)
        extra = sorted(found - expected)
        raise ContractError(
            f"observation terms missing {missing}, extra {extra}"
        )
    flat: list[float] = []
    for item in layout.terms:
        flat.extend(_as_floats(terms[item.name], item.size, item.name))
    if len(flat) != layout.size:
        raise ContractError(
            f"assembled observation has {len(flat)} values, layout has {layout.size}"
        )
    return tuple(flat)


def joint_position_targets(
    action: Sequence[object],
    *,
    default_rad: Sequence[float],
    lower_rad: Sequence[float],
    upper_rad: Sequence[float],
    scale_rad: float,
    clip: float | None = None,
) -> tuple[float, ...]:
    """Decode an action into joint position targets.

    ``target = clamp(default + scale * clip(action, ±clip), limits)``.
    When ``clip`` is omitted the raw action is scaled and then clamped to
    the joint limits. Values are radians at the joint.
    """

    scale = _positive_finite(scale_rad, "action scale")
    defaults = _as_floats(default_rad, None, "default_rad")
    lower = _as_floats(lower_rad, len(defaults), "lower_rad")
    upper = _as_floats(upper_rad, len(defaults), "upper_rad")
    raw = _as_floats(action, len(defaults), "action")
    if clip is not None:
        limit = _non_negative_finite(clip, "action clip")
        raw = tuple(min(limit, max(-limit, value)) for value in raw)
    targets: list[float] = []
    for index, value in enumerate(raw):
        if lower[index] > upper[index]:
            raise ContractError(f"joint {index} lower limit is above the upper limit")
        if not lower[index] <= defaults[index] <= upper[index]:
            raise ContractError(f"joint {index} default pose is outside its limits")
        target = defaults[index] + scale * value
        targets.append(min(upper[index], max(lower[index], target)))
    return tuple(targets)


def _joint_names(joint_names: Sequence[str]) -> tuple[str, ...]:
    names = _optional_names(joint_names, "joint names")
    if not names:
        raise ContractError("joint names must be a non-empty sequence of strings")
    return names


def _optional_names(joint_names: Sequence[str], label: str) -> tuple[str, ...]:
    if isinstance(joint_names, (str, bytes)):
        raise ContractError(f"{label} must be a sequence of strings")
    names = tuple(joint_names)
    if not all(isinstance(name, str) and name for name in names):
        raise ContractError(f"{label} must be a sequence of strings")
    if len(set(names)) != len(names):
        raise ContractError(f"{label} must be unique")
    return names


def _control_hz(control_hz: float) -> None:
    if isinstance(control_hz, bool) or isinstance(control_hz, str):
        raise ContractError("control rate must be a number")
    try:
        value = float(control_hz)
    except (TypeError, ValueError) as exc:
        raise ContractError("control rate must be a number") from exc
    if not math.isfinite(value) or value <= 0:
        raise ContractError("control rate must be a positive finite number")


def _positive_finite(value: object, label: str) -> float:
    number = _real(value, label)
    if number <= 0:
        raise ContractError(f"{label} must be positive")
    return number


def _non_negative_finite(value: object, label: str) -> float:
    number = _real(value, label)
    if number < 0:
        raise ContractError(f"{label} must be non-negative")
    return number


def _real(value: object, label: str) -> float:
    if isinstance(value, (bool, str, bytes)):
        raise ContractError(f"{label} must be a number")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{label} must be a number") from exc
    if not math.isfinite(number):
        raise ContractError(f"{label} must be finite")
    return number


def _as_floats(
    values: Sequence[object],
    size: int | None,
    label: str,
) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise ContractError(f"{label} must be a sequence of numbers")
    try:
        items = tuple(values)
    except TypeError as exc:
        raise ContractError(f"{label} must be a sequence of numbers") from exc
    if size is not None and len(items) != size:
        raise ContractError(f"{label} must have {size} values, got {len(items)}")
    return tuple(_real(item, label) for item in items)
