# SPDX-License-Identifier: Apache-2.0

"""Load the robot description.

Kinematics, joint names, ranges, and torque limits always come from
``macrodog_contract.load_robot``. ``cad/export/robot_model.json`` supplies
the link inertias and the primitive collisions. Shell mass in that file is
already inside the link inertias and is not added again. Meshes are not
loaded. The foot sphere radius and the leg joint offsets stay on the
parameter lengths.

An older manifest that lists ``links`` and ``shells`` still overlays the
baseline inertias. That path folds shell mass that is not already included.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from macrodog_contract import RobotParams, load_robot

from macrodog_sim.actuators import ActuatorSim, head_joint_for, joint_for, load_actuators
from macrodog_sim.model.baseline import baseline_model
from macrodog_sim.model.description import Body, Geom, Inertial, RobotModel, Shell
from macrodog_sim.model.inertia import as_matrix, as_six, combine
from macrodog_sim.paths import CAD_MANIFEST, MANIFEST_JSON, REPO_ROOT, SIM_ROOT

_CAD_SCHEMA = "0.1.0"


def load_model(
    manifest: Path | str | None = None,
    *,
    robot: RobotParams | None = None,
) -> tuple[RobotParams, RobotModel]:
    loaded = robot if robot is not None else load_robot()
    actuators = load_actuators()
    path = _resolve_manifest(manifest)
    data = None if path is None else json.loads(path.read_text(encoding="utf-8"))
    if data is not None and data.get("schema_version") == _CAD_SCHEMA:
        model = _model_from_cad(loaded, actuators, path, data)  # type: ignore[arg-type]
    else:
        model = baseline_model(loaded, actuators)
        if data is not None and path is not None:
            _overlay_cad(model, loaded, data)
            model.source = str(path)
        _enforce_kinematics(model, loaded)
        _fold_shells(model, loaded)
    _drop_shell_geoms(model)
    return loaded, model


def _resolve_manifest(manifest: Path | str | None) -> Path | None:
    if manifest is not None:
        path = Path(manifest)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    if CAD_MANIFEST.is_file():
        return CAD_MANIFEST
    if MANIFEST_JSON.is_file():
        return MANIFEST_JSON
    cad_root = REPO_ROOT / "cad"
    if cad_root.is_dir():
        found = sorted(cad_root.rglob("robot_model.json"))
        if found:
            return found[0]
    return None


def _model_from_cad(
    robot: RobotParams,
    actuators: ActuatorSim,
    path: Path,
    data: dict,
) -> RobotModel:
    """Build the body tree from the CAD export. The knee ratio is not stored."""

    digest = data.get("parameter_sha256")
    if digest != robot.sha256:
        raise ValueError(
            "CAD manifest parameter_sha256 does not match params/robot.toml"
        )
    if list(data.get("policy_joints", [])) != list(robot.joint_names):
        raise ValueError("CAD policy_joints are not the contract joint order")
    if list(data.get("outside_policy", [])) != list(robot.policy.outside_policy):
        raise ValueError("CAD outside_policy does not match the parameter file")
    links = {link["name"]: link for link in data["links"]}
    bodies: dict[str, Body] = {}
    for name, link in links.items():
        inertial = link["inertial"]
        products = inertial["inertia_kg_m2"]
        com = tuple(float(value) for value in inertial["com_m"])
        bodies[name] = Body(
            name=name,
            parent=None,
            pos=(0.0, 0.0, 0.0),
            inertial=Inertial(
                mass=float(inertial["mass_kg"]),
                com=com,  # type: ignore[arg-type]
                inertia=(
                    float(products["ixx"]),
                    float(products["iyy"]),
                    float(products["izz"]),
                    float(products["ixy"]),
                    float(products["ixz"]),
                    float(products["iyz"]),
                ),
            ),
            geoms=[
                _geom_from_export(name, item, com[1])
                for item in link.get("collision", [])
            ],
        )
    seen: list[str] = []
    head_seen: list[str] = []
    legs = set(robot.joint_names)
    heads = set(robot.head_joint_names)
    for joint in data["joints"]:
        child_name = joint["child"]
        if child_name not in bodies:
            raise ValueError(f"CAD joint {joint['name']} child {child_name} is missing")
        child = bodies[child_name]
        child.parent = joint["parent"]
        child.pos = tuple(float(value) for value in joint["origin_xyz_m"])  # type: ignore[assignment]
        if joint["type"] == "fixed":
            continue
        if joint["type"] != "revolute":
            raise ValueError(f"CAD joint {joint['name']} type {joint['type']} is not used")
        name = joint["name"]
        axis = tuple(float(value) for value in joint["axis"])
        if name in legs:
            seen.append(name)
            _check_origin(robot, joint)
            built = joint_for(robot, actuators, name)
        elif name in heads:
            head_seen.append(name)
            built = head_joint_for(robot, actuators, name)
        else:
            raise ValueError(f"CAD joint {name} is neither a leg joint nor a head joint")
        if not np.allclose(built.axis, axis, atol=1e-6):
            raise ValueError(
                f"{name} axis {axis} does not match the contract hinge {built.axis}"
            )
        # drive_ratio is the knee belt. It is not applied to the position target.
        child.joint = built
    if seen != list(robot.joint_names):
        raise ValueError("CAD revolute joints are not in contract order")
    if head_seen != list(robot.head_joint_names):
        raise ValueError("CAD head joints are not in contract order")
    root = robot.root_link
    if root not in bodies or bodies[root].parent is not None:
        raise ValueError(f"CAD root link {root} is missing")
    for name, body in bodies.items():
        if name != root and body.parent is None:
            raise ValueError(f"CAD link {name} is not connected")
    _lock_foot_primitives(bodies, robot)
    return RobotModel(
        bodies=bodies,
        shells=[],
        source=str(path),
        mass_nominal_kg=robot.mass_nominal_kg,
        assembled_mass_kg=float(data["mass_kg"]),
        shell_mass_kg=float(data["shell_mass_kg"]),
        shell_mass_included=True,
    )


def _check_origin(robot: RobotParams, joint: dict) -> None:
    leg, suffix = joint["name"].split("_", 1)
    y_sign = 1.0 if leg in {"fl", "rl"} else -1.0
    origin = [float(value) for value in joint["origin_xyz_m"]]
    if suffix == "hip_abduction":
        x = 0.0 if leg.startswith("f") else -robot.hip_spacing_m
        expected = [x, y_sign * robot.abduction_axis_y_m, 0.0]
    elif suffix == "hip_pitch":
        expected = [0.0, y_sign * robot.abduction_offset_m, 0.0]
    elif suffix == "knee":
        expected = [0.0, 0.0, -robot.thigh_m]
    else:
        raise ValueError(f"unknown joint {joint['name']}")
    if not np.allclose(origin, expected, atol=1e-6):
        raise ValueError(f"{joint['name']} origin {origin} is not {expected}")


def _geom_from_export(link: str, item: dict, com_y: float) -> Geom:
    kind = str(item["type"])
    if kind == "mesh":
        raise ValueError(f"{link} collision mesh is not loaded")
    if kind == "box":
        full = [float(value) for value in item["size_m"]]
        origin = [float(value) for value in item["origin_xyz_m"]]
        # The export writes a +y box on every hip. Right-leg COMs are at -y,
        # and a literal +y box occupies the same space as the left hip.
        if origin[1] * com_y < 0.0:
            origin[1] = -origin[1]
        return Geom(
            name=f"{link}_geom",
            shape="box",
            size=tuple(value / 2.0 for value in full),  # type: ignore[arg-type]
            pos=(origin[0], origin[1], origin[2]),
        )
    if kind == "capsule":
        start = [float(value) for value in item["from_m"]]
        end = [float(value) for value in item["to_m"]]
        return Geom(
            name=f"{link}_geom",
            shape="capsule",
            size=(float(item["radius_m"]),),
            fromto=(start[0], start[1], start[2], end[0], end[1], end[2]),
        )
    if kind == "sphere":
        leg = link.split("_", 1)[0]
        center = tuple(float(value) for value in item["center_m"])
        return Geom(
            name=f"{leg}_foot",
            shape="sphere",
            size=(float(item["radius_m"]),),
            pos=center,  # type: ignore[arg-type]
            role="foot",
            rgba=(0.12, 0.12, 0.12, 1.0),
        )
    raise ValueError(f"{link} collision type {kind} is not supported")


def _lock_foot_primitives(bodies: dict[str, Body], robot: RobotParams) -> None:
    radius = robot.foot_diameter_m / 2.0
    center = (0.0, 0.0, -robot.shank_m)
    found = 0
    for body in bodies.values():
        if not body.name.endswith("_shank"):
            continue
        for geom in body.geoms:
            if geom.role != "foot":
                continue
            if not np.allclose(geom.pos, center, atol=1e-6) or not np.isclose(
                geom.size[0], radius, atol=1e-6
            ):
                raise ValueError(
                    f"{geom.name} does not match the parameter foot ({center}, r={radius})"
                )
            geom.pos = center
            geom.size = (radius,)
            found += 1
    if found != 4:
        raise ValueError(f"expected 4 foot spheres, found {found}")


def _overlay_cad(model: RobotModel, robot: RobotParams, data: dict) -> None:
    for link in data.get("links", []):
        name = link["name"]
        if name not in model.bodies:
            raise ValueError(f"CAD link {name!r} is not a body in the v1 robot")
        body = model.bodies[name]
        inertial = link.get("inertial")
        if inertial is not None:
            six = tuple(float(value) for value in inertial["inertia"])
            if len(six) != 6:
                raise ValueError(f"{name} inertia must have 6 values")
            body.inertial = Inertial(
                mass=float(inertial["mass"]),
                com=tuple(float(value) for value in inertial["com"]),  # type: ignore[arg-type]
                inertia=six,  # type: ignore[arg-type]
            )
        if "collisions" in link:
            body.geoms = [_geom_from_cad(item) for item in link["collisions"]]
    if "shells" in data:
        model.shells = [_shell_from_cad(item, robot) for item in data["shells"]]


def _geom_from_cad(item: dict) -> Geom:
    fromto = item.get("fromto")
    return Geom(
        name=str(item["name"]),
        shape=str(item["shape"]),
        size=tuple(float(value) for value in item["size"]),
        pos=tuple(float(value) for value in item.get("pos", (0.0, 0.0, 0.0))),  # type: ignore[arg-type]
        fromto=None
        if fromto is None
        else tuple(float(value) for value in fromto),  # type: ignore[arg-type]
        role=str(item.get("role", "structure")),
    )


def _shell_from_cad(item: dict, robot: RobotParams) -> Shell:
    covers = str(item["covers"])
    if covers not in robot.shell_covers:
        raise ValueError(f"shell covers {covers!r} is not in {robot.shell_covers}")
    inertia = item.get("inertia")
    return Shell(
        name=str(item["name"]),
        link=str(item["link"]),
        covers=covers,
        mass=float(item["mass"]),
        com=tuple(float(value) for value in item["com"]),  # type: ignore[arg-type]
        inertia=None if inertia is None else tuple(float(value) for value in inertia),  # type: ignore[arg-type]
        included_in_link_inertial=bool(item.get("included_in_link_inertial", False)),
    )


def _enforce_kinematics(model: RobotModel, robot: RobotParams) -> None:
    """Keep the foot radius and the leg joint offsets on the parameter file."""

    foot_r = robot.foot_diameter_m / 2.0
    for name, body in model.bodies.items():
        if name.endswith("_foot"):
            body.pos = (body.pos[0], body.pos[1], -robot.shank_m)
            for geom in body.geoms:
                if geom.role == "foot" or geom.shape == "sphere":
                    geom.size = (foot_r,)
                    geom.role = "foot"
        if name.endswith("_shank"):
            body.pos = (0.0, 0.0, -robot.thigh_m)
        if name.endswith("_thigh"):
            # The outward offset is the abduction link length from the parameter file.
            y_sign = 1.0 if body.pos[1] >= 0.0 else -1.0
            body.pos = (0.0, y_sign * robot.abduction_offset_m, 0.0)


def _fold_shells(model: RobotModel, robot: RobotParams) -> None:
    for shell in model.shells:
        if shell.covers not in robot.shell_covers:
            raise ValueError(f"shell {shell.name} covers {shell.covers!r}")
        if shell.link not in model.bodies:
            raise ValueError(f"shell {shell.name} is on unknown link {shell.link}")
        if shell.included_in_link_inertial:
            continue
        body = model.bodies[shell.link]
        same_com = np.allclose(body.inertial.com, shell.com, atol=1e-9)
        if shell.inertia is None and same_com:
            scale = (body.inertial.mass + shell.mass) / body.inertial.mass
            matrix = as_matrix(body.inertial.inertia) * scale
            body.inertial = Inertial(
                mass=body.inertial.mass + shell.mass,
                com=body.inertial.com,
                inertia=as_six(matrix),
            )
            continue
        shell_inertia = (
            as_matrix(shell.inertia)
            if shell.inertia is not None
            else as_matrix(body.inertial.inertia)
            * (shell.mass / body.inertial.mass)
        )
        mass, com, matrix = combine(
            [
                (
                    body.inertial.mass,
                    np.asarray(body.inertial.com),
                    as_matrix(body.inertial.inertia),
                ),
                (shell.mass, np.asarray(shell.com), shell_inertia),
            ]
        )
        body.inertial = Inertial(mass=mass, com=(float(com[0]), float(com[1]), float(com[2])), inertia=as_six(matrix))


def _drop_shell_geoms(model: RobotModel) -> None:
    for body in model.bodies.values():
        body.geoms = [
            geom
            for geom in body.geoms
            if geom.role not in {"shell", "cosmetic"} and "shell" not in geom.name
        ]


def folded_mass(model: RobotModel) -> float:
    return float(sum(body.inertial.mass for body in model.bodies.values()))


def generated_dir() -> Path:
    return SIM_ROOT / "model" / "generated"
