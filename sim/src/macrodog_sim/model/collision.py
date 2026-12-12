# SPDX-License-Identifier: Apache-2.0

"""Which body pairs are allowed to contact.

Parent-child pairs, a whole leg chain, and the welded hip modules are
excluded. Legs may touch the trunk and the other legs. Feet and the trunk
may touch the ground; that is a world geom, not a body pair.
"""

from __future__ import annotations

WELDED = frozenset({
    "hip_front",
    "hip_rear",
    "bridge",
    "head_yaw_link",
    "head_pitch_link",
    "head_roll_link",
    "head",
    "jaw",
    "ear_left",
    "ear_right",
})
LEG_PREFIXES = ("fl_", "fr_", "rl_", "rr_")


def leg_of(name: str) -> str | None:
    for prefix in LEG_PREFIXES:
        if name.startswith(prefix):
            return prefix[:-1]
    return None


def is_excluded(name_a: str, name_b: str, parent: dict[str, str | None]) -> bool:
    if parent.get(name_a) == name_b or parent.get(name_b) == name_a:
        return True
    leg_a = leg_of(name_a)
    leg_b = leg_of(name_b)
    if leg_a is not None and leg_a == leg_b:
        return True
    if name_a in WELDED and name_b in WELDED:
        return True
    # The exported hip_front box is an envelope around both hip modules and the
    # spine. It overlaps the legs that mount to it, so that pair is not a contact.
    if (name_a == "hip_front" and leg_b is not None) or (
        name_b == "hip_front" and leg_a is not None
    ):
        return True
    return False


def exclude_pairs(
    body_names: list[str],
    parent: dict[str, str | None],
) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for index, name_a in enumerate(body_names):
        for name_b in body_names[index + 1 :]:
            if is_excluded(name_a, name_b, parent):
                pairs.append((name_a, name_b))
    return pairs
