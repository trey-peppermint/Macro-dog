# SPDX-License-Identifier: Apache-2.0
"""Original solids built from sketches. Millimetres. No imported geometry."""

from __future__ import annotations

import math

from build123d import Box, Color, Cylinder, Ellipse, Plane, Pos, Rot, Sphere, loft


def paint(shape, rgb: tuple[float, float, float] | None):
    """Set a display colour. ``None`` leaves the kernel default."""

    if rgb is not None:
        shape.color = Color(rgb[0], rgb[1], rgb[2])
    return shape


def shifted(shape, x: float = 0.0, y: float = 0.0, z: float = 0.0,
            rx: float = 0.0, ry: float = 0.0, rz: float = 0.0):
    """Move a solid. Rotations are degrees and run before the translation."""

    return Pos(x, y, z) * Rot(rx, ry, rz) * shape


def fuse(shapes):
    acc = shapes[0]
    for shape in shapes[1:]:
        acc = acc + shape
    return acc


def cut(shape, tools):
    tool = tools[0] if len(tools) == 1 else fuse(list(tools))
    return shape - tool


def cylinder_x(radius: float, length: float):
    return Rot(0, 90, 0) * Cylinder(radius, length)


def cylinder_y(radius: float, length: float):
    return Rot(90, 0, 0) * Cylinder(radius, length)


def cylinder_z(radius: float, length: float):
    return Cylinder(radius, length)


def tube_x(od: float, id_: float, length: float):
    return cylinder_x(od / 2.0, length) - cylinder_x(id_ / 2.0, length + 2.0)


def tube_y(od: float, id_: float, length: float):
    return cylinder_y(od / 2.0, length) - cylinder_y(id_ / 2.0, length + 2.0)


def tube_z(od: float, id_: float, length: float):
    return cylinder_z(od / 2.0, length) - cylinder_z(id_ / 2.0, length + 2.0)


def hollow_sphere(outer: float, inner: float):
    return Sphere(outer) - Sphere(inner)


def _loft_yz(stations: list[tuple[float, float, float]]):
    """Loft ellipses along +x. Each station is (x, y radius, z radius)."""

    return loft([Plane.YZ.offset(x) * Ellipse(y_r, z_r) for x, y_r, z_r in stations])


def _loft_xy(stations: list[tuple[float, float, float]]):
    """Loft ellipses along +z. Each station is (z, x radius, y radius)."""

    return loft([Plane.XY.offset(z) * Ellipse(x_r, y_r) for z, x_r, y_r in stations])


def _open_inner(stations: list[tuple[float, float, float]], wall: float):
    """Shrink a station list and run the inner profile past both ends."""

    inner: list[tuple[float, float, float]] = []
    last = len(stations) - 1
    for i, (t, a, b) in enumerate(stations):
        if a <= wall or b <= wall:
            raise ValueError("shell wall is thicker than the section")
        if i == 0:
            t = t - 2.0
        elif i == last:
            t = t + 2.0
        inner.append((t, a - wall, b - wall))
    return inner


def shell_x(stations: list[tuple[float, float, float]], wall: float):
    """Open rounded tube along +x. Stations are (x, y radius, z radius)."""

    outer = _loft_yz(stations)
    inner = _loft_yz(_open_inner(stations, wall))
    return outer - inner


def shell_z(stations: list[tuple[float, float, float]], wall: float):
    """Open rounded tube along +z. Stations are (z, x radius, y radius)."""

    outer = _loft_xy(stations)
    inner = _loft_xy(_open_inner(stations, wall))
    return outer - inner


def hollow_x(stations: list[tuple[float, float, float]], wall: float):
    """Closed hollow body along +x. The inner loft is inset from both ends."""

    outer = _loft_yz(stations)
    last = len(stations) - 1
    inner: list[tuple[float, float, float]] = []
    for i, (x, y_r, z_r) in enumerate(stations):
        if y_r <= wall or z_r <= wall:
            raise ValueError("hollow wall is thicker than the section")
        if i == 0:
            x = x + wall
        elif i == last:
            x = x - wall
        inner.append((x, y_r - wall, z_r - wall))
    return outer - _loft_yz(inner)


def bolt_holes_z(count: int, bcd: float, diameter: float, length: float, z: float = 0.0):
    """Holes parallel to z, centred on the origin, for a bolt circle in XY."""

    holes = []
    radius = bcd / 2.0
    for i in range(count):
        angle = math.radians(i * 360.0 / count + (22.5 if count == 4 else 0.0))
        holes.append(
            shifted(
                cylinder_z(diameter / 2.0, length),
                x=radius * math.cos(angle),
                y=radius * math.sin(angle),
                z=z,
            )
        )
    return holes


def mirror_y(shape):
    """Reflect across the XZ plane. A right leg is this reflection of a left leg."""

    return shape.mirror(Plane.XZ)


def require_solid(shape, name: str):
    """Return the single manifold solid, or raise with the part name."""

    if shape is None or not shape.is_valid or not shape.is_manifold:
        raise RuntimeError(f"{name} is not a valid manifold solid")
    solids = list(shape.solids())
    if len(solids) != 1:
        raise RuntimeError(f"{name} is {len(solids)} solids, expected one")
    solid = solids[0]
    if not solid.is_valid or not solid.is_manifold or solid.volume <= 0.0:
        raise RuntimeError(f"{name} collapsed during construction")
    return solid
