# SPDX-License-Identifier: Apache-2.0

"""Inertia helpers. Tensors are about the centre of mass, in kilograms and metres."""

from __future__ import annotations

import numpy as np

SIX = tuple[float, float, float, float, float, float]


def box_inertia(mass: float, full_size: tuple[float, float, float]) -> np.ndarray:
    """Diagonal inertia of a solid box about its centre. ``full_size`` is x, y, z."""

    sx, sy, sz = full_size
    return np.diag(
        [
            mass * (sy * sy + sz * sz) / 12.0,
            mass * (sx * sx + sz * sz) / 12.0,
            mass * (sx * sx + sy * sy) / 12.0,
        ]
    )


def capsule_inertia(mass: float, radius: float, length: float) -> np.ndarray:
    """Solid-cylinder approximation of a capsule whose axis is local z."""

    axial = 0.5 * mass * radius * radius
    transverse = 0.25 * mass * radius * radius + mass * length * length / 12.0
    return np.diag([transverse, transverse, axial])


def sphere_inertia(mass: float, radius: float) -> np.ndarray:
    moment = 0.4 * mass * radius * radius
    return np.diag([moment, moment, moment])


def as_matrix(inertia: np.ndarray | SIX) -> np.ndarray:
    array = np.asarray(inertia, dtype=float)
    if array.shape == (3, 3):
        return 0.5 * (array + array.T)
    if array.shape == (6,):
        ixx, iyy, izz, ixy, ixz, iyz = array
        return np.array(
            [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]],
            dtype=float,
        )
    raise ValueError(f"inertia must have shape (3, 3) or (6,), got {array.shape}")


def as_six(inertia: np.ndarray) -> SIX:
    matrix = as_matrix(inertia)
    return (
        float(matrix[0, 0]),
        float(matrix[1, 1]),
        float(matrix[2, 2]),
        float(matrix[0, 1]),
        float(matrix[0, 2]),
        float(matrix[1, 2]),
    )


def parallel_axis(inertia: np.ndarray, mass: float, com: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Move an inertia tensor from ``com`` to ``origin``."""

    offset = np.asarray(com, dtype=float) - np.asarray(origin, dtype=float)
    shift = mass * (float(offset @ offset) * np.eye(3) - np.outer(offset, offset))
    return as_matrix(inertia) + shift


def combine(
    parts: list[tuple[float, np.ndarray, np.ndarray]],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Combine ``(mass, com, inertia about com)`` parts into one body."""

    total = float(sum(mass for mass, _, _ in parts))
    if total <= 0.0:
        raise ValueError("combined mass must be positive")
    com = sum(mass * np.asarray(part_com, dtype=float) for mass, part_com, _ in parts) / total
    inertia = np.zeros((3, 3))
    for mass, part_com, part_inertia in parts:
        inertia += parallel_axis(part_inertia, mass, part_com, com)
    return total, com, inertia


def is_physical(inertia: np.ndarray, *, minimum: float = 1e-8) -> bool:
    """Positive-definite and satisfies the triangle inequalities on principal moments."""

    moments = np.linalg.eigvalsh(as_matrix(inertia))
    if np.any(moments <= minimum):
        return False
    ordered = np.sort(moments)
    return bool(
        ordered[0] + ordered[1] >= ordered[2] - 1e-9
        and ordered[0] + ordered[2] >= ordered[1] - 1e-9
        and ordered[1] + ordered[2] >= ordered[0] - 1e-9
    )
