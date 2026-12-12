# SPDX-License-Identifier: Apache-2.0
"""Geometry checks shared by the CLI and the tests."""

from __future__ import annotations

from macrodog_cad.audit import problems as audit_problems
from macrodog_cad.kernel import (
    bounding_size_mm,
    fits_print_bed,
    positive_definite,
    triangle_inequality,
)
from macrodog_cad.model import RobotModel

# Printed housings and cosmetic shells. Tubes and cut plate are not limited
# by the printer volume.
_PRINTED = {"fdm"}


def problems(model: RobotModel) -> list[str]:
    """Human-readable failures. An empty list means the model passes."""

    found: list[str] = []
    robot = model.params
    names = model.policy_joint_names()
    if names != robot.joint_names:
        found.append(f"policy joint order {names} != parameter order")
    if any(joint.policy for joint in model.joints if joint.joint_type == "fixed"):
        found.append("a fixed joint is marked as a policy joint")
    if "head_mount" not in {joint.name for joint in model.joints}:
        found.append("head mount is missing")
    head = next(joint for joint in model.joints if joint.name == "head_mount")
    if head.policy or head.joint_type != "fixed":
        found.append("head mount must be a fixed joint outside the policy")
    for name in robot.policy.outside_policy:
        if name in names:
            found.append(f"{name} is inside the locomotion policy")

    if model.mass_kg > robot.mass_cap_kg + 1.0e-6:
        found.append(f"mass {model.mass_kg:.3f} kg exceeds cap {robot.mass_cap_kg:.3f} kg")
    if model.shell_mass_kg <= 0.0:
        found.append("cosmetic shell mass is missing from the model")
    floor = robot.actuator.count * robot.actuator.mass_kg + robot.battery.mass_kg
    if model.mass_kg < floor:
        found.append("assembled mass is below the actuator and battery masses")

    link_mass = {link.name: link.mass_kg for link in model.links}
    breakdown = {}
    for link in model.links:
        if not positive_definite(link.inertia):
            found.append(f"{link.name} inertia is not positive definite")
        if not triangle_inequality(link.inertia):
            found.append(f"{link.name} inertia fails the triangle inequality")
        part_mass = sum(part.mass_kg for part in link.parts)
        if abs(part_mass - link.mass_kg) > 1.0e-6:
            found.append(f"{link.name} mass does not match its parts")
        breakdown[link.name] = part_mass
        shell_here = sum(part.mass_kg for part in link.parts if part.cosmetic)
        if shell_here - link.mass_kg > 1.0e-9:
            found.append(f"{link.name} shell mass is not inside the link inertia")
    if abs(sum(link_mass.values()) - model.mass_kg) > 1.0e-6:
        found.append("link masses do not sum to the robot")
    if abs(sum(breakdown.values()) - model.mass_kg) > 1.0e-6:
        found.append("part masses do not sum to the robot")

    bed = robot.shell_bed_mm
    saw_long_tube = False
    for part in model.parts:
        size = bounding_size_mm(part.solid)
        if part.process == "tube" and max(size) > max(bed) + 1.0:
            saw_long_tube = True
        if part.process not in _PRINTED:
            continue
        if not fits_print_bed(size, bed, part.print_up):
            found.append(
                f"{part.name} does not fit the {bed[0]:.0f}×{bed[1]:.0f}×{bed[2]:.0f} mm bed "
                f"(size {size[0]:.1f}×{size[1]:.1f}×{size[2]:.1f}, up {part.print_up})"
            )
        if part.load_bearing and part.material == robot.shell_material:
            found.append(f"{part.name} is both load-bearing and a {robot.shell_material} shell")
    if not saw_long_tube:
        found.append("spine tubes should be longer than the printer bed")

    structure = set(robot.structure_materials)
    for part in model.parts:
        if part.load_bearing and part.material not in structure:
            found.append(f"{part.name} load path uses {part.material}, not {sorted(structure)}")
        if part.cosmetic and part.material != robot.shell_material:
            found.append(f"{part.name} cosmetic material is {part.material}")
        if part.cosmetic and part.load_bearing:
            found.append(f"{part.name} is marked cosmetic and load-bearing")
    covers = set(robot.shell_covers)
    present = set()
    for part in model.parts:
        if not part.cosmetic:
            continue
        if "shell" in part.name and ("thigh" in part.name or "shank" in part.name):
            present.add("legs")
        if "cowl" in part.name:
            present.add("legs")
        if part.name == "bridge_shell":
            present.add("bridge")
        if part.name == "head_shell":
            present.add("head")
    if present != covers:
        found.append(f"shell covers {sorted(present)} != {sorted(covers)}")
    found.extend(audit_problems(model))
    return found
