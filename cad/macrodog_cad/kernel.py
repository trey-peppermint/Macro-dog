# SPDX-License-Identifier: Apache-2.0
"""Mass properties and exporters.

build123d's inertia matrix is the volume moment about the centre of mass,
in the shape's current axes (millimetres). Mass properties below convert
that to kilograms and metres. Callers never touch the geometry kernel.
"""

from __future__ import annotations

from build123d import Unit, export_step, export_stl

from macrodog_cad.geom import require_solid

MM_TO_M = 1.0e-3
# volume moment (mm^5) * (kg / mm^3) = kg·mm²; × 1e-6 = kg·m².
_INERTIA_SCALE = 1.0e-6


def as_xyz(vector) -> tuple[float, float, float]:
    return (float(vector.X), float(vector.Y), float(vector.Z))


def mass_of(solid, density_kg_m3: float, override_kg: float | None) -> float:
    if override_kg is not None:
        return float(override_kg)
    volume_m3 = float(solid.volume) * 1.0e-9
    return volume_m3 * density_kg_m3


def inertia_about_com(solid, mass_kg: float) -> list[list[float]]:
    """3×3 inertia about the centre of mass, kg·m², in the solid's axes."""

    volume = float(solid.volume)
    if volume <= 0.0 or mass_kg < 0.0:
        raise RuntimeError("inertia requested for an empty solid")
    factor = (mass_kg / volume) * _INERTIA_SCALE
    raw = solid.matrix_of_inertia
    return [[float(raw[r][c]) * factor for c in range(3)] for r in range(3)]


def combine_inertias(items: list[tuple[float, tuple[float, float, float], list[list[float]]]]):
    """Parallel-axis sum. Each item is (mass, com metres, inertia about that com)."""

    mass = sum(item[0] for item in items)
    if mass <= 0.0:
        raise RuntimeError("link mass is zero")
    com = [0.0, 0.0, 0.0]
    for part_mass, part_com, _ in items:
        for axis in range(3):
            com[axis] += part_mass * part_com[axis]
    com = [value / mass for value in com]
    total = [[0.0, 0.0, 0.0] for _ in range(3)]
    for part_mass, part_com, inertia in items:
        offset = [part_com[axis] - com[axis] for axis in range(3)]
        r2 = offset[0] ** 2 + offset[1] ** 2 + offset[2] ** 2
        for row in range(3):
            for col in range(3):
                total[row][col] += inertia[row][col]
                kron = 1.0 if row == col else 0.0
                total[row][col] += part_mass * (r2 * kron - offset[row] * offset[col])
    return mass, (com[0], com[1], com[2]), total


def positive_definite(inertia: list[list[float]], tol: float = 1.0e-9) -> bool:
    """Sylvester's criterion, scaled to the diagonal so a small link still counts.

    A 50 g servo has principal moments near 1e-5 kg·m², so the determinant is
    near 1e-15. An absolute cutoff of 1e-12 would reject that real inertia.
    """

    a = inertia[0][0]
    b = inertia[1][1]
    c = inertia[2][2]
    d = inertia[0][1]
    e = inertia[0][2]
    f = inertia[1][2]
    minor2 = a * b - d * d
    det = (
        a * (b * c - f * f)
        - d * (d * c - e * f)
        + e * (d * f - b * e)
    )
    scale = max(abs(a), abs(b), abs(c))
    return a > tol * scale and minor2 > tol * scale * scale and det > tol * scale ** 3


def triangle_inequality(inertia: list[list[float]], tol: float = 1.0e-9) -> bool:
    a, b, c = inertia[0][0], inertia[1][1], inertia[2][2]
    return a + b + tol >= c and a + c + tol >= b and b + c + tol >= a


def mesh_watertight(solid, tolerance: float = 0.8) -> tuple[bool, int]:
    """True when every triangle edge is shared by two triangles.

    The kernel does not weld vertices across faces, so edges are matched by
    position. A closed solid is watertight; a broken mesh is not.
    """

    vertices, triangles = solid.tessellate(tolerance)
    scale = 1.0e3  # 0.001 mm, finer than the tessellation chord
    unique: dict[tuple[int, int, int], int] = {}
    remap: list[int] = []
    for vertex in vertices:
        key = (round(vertex.X * scale), round(vertex.Y * scale), round(vertex.Z * scale))
        index = unique.get(key)
        if index is None:
            index = len(unique)
            unique[key] = index
        remap.append(index)
    counts: dict[tuple[int, int], int] = {}
    for tri in triangles:
        ids = [remap[int(tri[0])], remap[int(tri[1])], remap[int(tri[2])]]
        if len(set(ids)) < 3:
            continue
        for start in range(3):
            edge = (ids[start], ids[(start + 1) % 3])
            key = edge if edge[0] < edge[1] else (edge[1], edge[0])
            counts[key] = counts.get(key, 0) + 1
    open_edges = sum(1 for count in counts.values() if count != 2)
    return open_edges == 0, len(triangles)


def bounding_size_mm(solid) -> tuple[float, float, float]:
    size = solid.bounding_box().size
    return (float(size.X), float(size.Y), float(size.Z))


def fits_print_bed(size_mm: tuple[float, float, float], bed_mm: tuple[float, float, float],
                   up: str) -> bool:
    """The print-up axis is the bed's height. The other two may swap in the plane."""

    order = {"x": 0, "y": 1, "z": 2}
    height = size_mm[order[up]]
    plane = [size_mm[i] for i in range(3) if i != order[up]]
    bed_height = bed_mm[2]
    bed_plane = sorted((bed_mm[0], bed_mm[1]))
    part_plane = sorted(plane)
    slack = 0.5
    return height <= bed_height + slack and part_plane[0] <= bed_plane[0] + slack and (
        part_plane[1] <= bed_plane[1] + slack
    )


def export_solid(solid, path: str, kind: str, unit: str = "mm") -> None:
    """Write STL or STEP. STL ``unit='m'`` scales the copy by 0.001 first."""

    shape = require_solid(solid, path)
    if kind == "stl" and unit == "m":
        shape = shape.scale(MM_TO_M)
        export_stl(shape, path, tolerance=0.0004, angular_tolerance=0.3)
        return
    if kind == "stl":
        export_stl(shape, path, tolerance=0.4, angular_tolerance=0.3)
        return
    if kind == "step":
        # Fixed timestamp so two exports of an unchanged solid match on one machine.
        export_step(shape, path, unit=Unit.MM, timestamp="2026-12-12T00:00:00")
        return
    raise ValueError(f"unsupported export kind {kind!r}")
