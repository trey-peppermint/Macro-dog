# SPDX-License-Identifier: Apache-2.0

"""Baseline inertias used until CAD writes ``robot_model.json``.

The split follows the sizing note and is trimmed so the folded mass equals
``robot.mass_nominal_kg``. Shell mass is a separate record. The loader folds
it onto the covered links and does not emit shell collision geoms.
"""

from __future__ import annotations

import numpy as np
from macrodog_contract import RobotParams

from macrodog_sim.actuators import ActuatorSim, joint_for
from macrodog_sim.model.description import Body, Geom, Inertial, RobotModel, Shell
from macrodog_sim.model.inertia import as_six, box_inertia, capsule_inertia, sphere_inertia

_FRAME = (0.55, 0.58, 0.62, 1.0)
_LEG = (0.42, 0.45, 0.48, 1.0)
_FOOT = (0.12, 0.12, 0.12, 1.0)
_BRIDGE = (0.16, 0.16, 0.16, 1.0)


def _inertial(mass: float, com: tuple[float, float, float], matrix: np.ndarray) -> Inertial:
    return Inertial(mass=mass, com=com, inertia=as_six(matrix))


def baseline_model(robot: RobotParams, actuators: ActuatorSim) -> RobotModel:
    actuator_mass = robot.actuator.mass_kg
    battery = robot.battery.mass_kg
    # Fixed lumps from the sizing note. Fasteners take whatever is left so the
    # folded robot matches the parameter-file nominal mass (9.5 kg, not 9.53).
    frame = 0.300
    compute = 0.200
    power = 0.350
    bridge_mass = 0.350
    head_mass = 0.020
    yoke = 0.105
    thigh_structure = 0.175
    shank_mass = 0.070
    foot_mass = 0.030
    shell_thigh = 0.025
    shell_shank = 0.015
    shell_bridge = 0.080
    shell_head = 0.060

    hip_pitch_assembly = yoke + actuator_mass
    thigh_assembly = thigh_structure + actuator_mass
    structural = (
        4 * actuator_mass
        + 2 * frame
        + compute
        + battery
        + power
        + bridge_mass
        + head_mass
        + 4 * (hip_pitch_assembly + thigh_assembly + shank_mass + foot_mass)
    )
    shells_total = 4 * (shell_thigh + shell_shank) + shell_bridge + shell_head
    fasteners = robot.mass_nominal_kg - structural - shells_total
    if fasteners <= 0.0:
        raise ValueError(
            f"baseline lumps exceed the nominal mass by {-fasteners:.4f} kg"
        )
    fastener_each = fasteners / 2.0

    hip_front_mass = 2 * actuator_mass + frame + compute + fastener_each
    hip_rear_mass = 2 * actuator_mass + frame + battery + power + fastener_each

    thigh = robot.thigh_m
    shank = robot.shank_m
    foot_r = robot.foot_diameter_m / 2.0
    y_hip = robot.abduction_axis_y_m
    y_out = robot.abduction_offset_m

    hip_box = (0.28, 0.18, 0.10)
    bodies: dict[str, Body] = {}

    def add(body: Body) -> None:
        bodies[body.name] = body

    add(
        Body(
            name="hip_front",
            parent=None,
            pos=(0.0, 0.0, 0.0),
            inertial=_inertial(
                hip_front_mass,
                (0.0, 0.0, 0.0),
                box_inertia(hip_front_mass, hip_box),
            ),
            geoms=[
                Geom(
                    "hip_front_geom",
                    "box",
                    tuple(half / 2.0 for half in hip_box),
                    rgba=_FRAME,
                )
            ],
        )
    )
    add(
        Body(
            name="head",
            parent="hip_front",
            pos=(0.16, 0.0, 0.04),
            inertial=_inertial(
                head_mass,
                (0.0, 0.0, 0.0),
                box_inertia(head_mass, (0.08, 0.08, 0.06)),
            ),
        )
    )
    add(
        Body(
            name="bridge",
            parent="hip_front",
            pos=(-robot.hip_spacing_m / 2.0, 0.0, 0.0),
            inertial=_inertial(
                bridge_mass,
                (0.0, 0.0, 0.0),
                capsule_inertia(bridge_mass, 0.02, robot.hip_spacing_m * 0.55),
            ),
            geoms=[
                Geom(
                    "bridge_geom",
                    "capsule",
                    (0.02,),
                    fromto=(
                        robot.hip_spacing_m * 0.22,
                        0.0,
                        0.0,
                        -robot.hip_spacing_m * 0.22,
                        0.0,
                        0.0,
                    ),
                    rgba=_BRIDGE,
                )
            ],
        )
    )
    add(
        Body(
            name="hip_rear",
            parent="hip_front",
            pos=(-robot.hip_spacing_m, 0.0, 0.0),
            inertial=_inertial(
                hip_rear_mass,
                (0.0, 0.0, 0.0),
                box_inertia(hip_rear_mass, hip_box),
            ),
            geoms=[
                Geom(
                    "hip_rear_geom",
                    "box",
                    tuple(half / 2.0 for half in hip_box),
                    rgba=_FRAME,
                )
            ],
        )
    )

    shells: list[Shell] = [
        Shell("bridge_shell", "bridge", "bridge", shell_bridge, (0.0, 0.0, 0.0)),
        Shell("head_shell", "head", "head", shell_head, (0.0, 0.0, 0.0)),
    ]

    for leg, hip_name, y_sign in (
        ("fl", "hip_front", 1.0),
        ("fr", "hip_front", -1.0),
        ("rl", "hip_rear", 1.0),
        ("rr", "hip_rear", -1.0),
    ):
        abad = f"{leg}_abad"
        thigh_name = f"{leg}_thigh"
        shank_name = f"{leg}_shank"
        foot_name = f"{leg}_foot"
        add(
            Body(
                name=abad,
                parent=hip_name,
                pos=(0.0, y_sign * y_hip, 0.0),
                inertial=_inertial(
                    hip_pitch_assembly,
                    (0.0, y_sign * y_out, 0.0),
                    box_inertia(hip_pitch_assembly, (0.06, 0.05, 0.05)),
                ),
                joint=joint_for(robot, actuators, f"{leg}_hip_abduction"),
                geoms=[
                    Geom(
                        f"{leg}_abad_geom",
                        "box",
                        (0.03, 0.025, 0.025),
                        pos=(0.0, y_sign * y_out * 0.5, 0.0),
                        rgba=_LEG,
                    )
                ],
            )
        )
        add(
            Body(
                name=thigh_name,
                parent=abad,
                pos=(0.0, y_sign * y_out, 0.0),
                inertial=_inertial(
                    thigh_assembly,
                    (0.0, 0.0, -0.04),
                    capsule_inertia(thigh_assembly, 0.028, thigh),
                ),
                joint=joint_for(robot, actuators, f"{leg}_hip_pitch"),
                geoms=[
                    Geom(
                        f"{leg}_thigh_geom",
                        "capsule",
                        (0.028,),
                        fromto=(0.0, 0.0, 0.0, 0.0, 0.0, -thigh),
                        rgba=_LEG,
                    )
                ],
            )
        )
        add(
            Body(
                name=shank_name,
                parent=thigh_name,
                pos=(0.0, 0.0, -thigh),
                inertial=_inertial(
                    shank_mass,
                    (0.0, 0.0, -shank / 2.0),
                    capsule_inertia(shank_mass, 0.016, shank),
                ),
                joint=joint_for(robot, actuators, f"{leg}_knee"),
                geoms=[
                    Geom(
                        f"{leg}_shank_geom",
                        "capsule",
                        (0.016,),
                        # Stop short of the foot so the sphere is the ground contact.
                        fromto=(0.0, 0.0, -0.02, 0.0, 0.0, -(shank - 0.045)),
                        rgba=_LEG,
                    )
                ],
            )
        )
        add(
            Body(
                name=foot_name,
                parent=shank_name,
                pos=(0.0, 0.0, -shank),
                inertial=_inertial(
                    foot_mass,
                    (0.0, 0.0, 0.0),
                    sphere_inertia(foot_mass, foot_r),
                ),
                geoms=[
                    Geom(
                        f"{leg}_foot",
                        "sphere",
                        (foot_r,),
                        role="foot",
                        rgba=_FOOT,
                    )
                ],
            )
        )
        shells.append(
            Shell(
                f"{leg}_thigh_shell",
                thigh_name,
                "legs",
                shell_thigh,
                (0.0, 0.0, -0.04),
            )
        )
        shells.append(
            Shell(
                f"{leg}_shank_shell",
                shank_name,
                "legs",
                shell_shank,
                (0.0, 0.0, -shank / 2.0),
            )
        )

    return RobotModel(
        bodies=bodies,
        shells=shells,
        source="baseline",
        mass_nominal_kg=robot.mass_nominal_kg,
    )
