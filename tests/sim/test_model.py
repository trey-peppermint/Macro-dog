# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from macrodog_contract import load_robot
from macrodog_sim.config import DECIMATION, PHYSICS_TIMESTEP_S
from macrodog_sim.model.build_mjcf import check_model, robot_xml
from macrodog_sim.model.inertia import is_physical
from macrodog_sim.model.loader import folded_mass, load_model
from macrodog_sim.paths import MANIFEST_JSON, ROBOT_XML, SCENE_XML


def _compiled_scene():
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    return model


def test_xml_compiles_and_matches_contract():
    robot, description = load_model()
    model = _compiled_scene()
    mujoco.MjModel.from_xml_path(str(ROBOT_XML))
    hinge = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index)
        for index in range(model.njnt)
        if model.jnt_type[index] == mujoco.mjtJoint.mjJNT_HINGE
    ]
    actuators = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, index)
        for index in range(model.nu)
    ]
    assert tuple(hinge) == (*robot.head_joint_names, *robot.joint_names)
    assert tuple(actuators) == (*robot.joint_names, *robot.head_joint_names)
    assert model.nu == 18
    assembled = description.assembled_mass_kg
    assert assembled is not None
    assert (
        abs(float(model.body_mass.sum()) - folded_mass(description)) / assembled < 0.001
    )
    assert abs(folded_mass(description) - assembled) / assembled < 0.001
    assert folded_mass(description) <= robot.mass_cap_kg
    assert description.shell_mass_included
    # Shell mass is already in the link inertias. Adding it again exceeds the cap.
    assert folded_mass(description) + description.shell_mass_kg > robot.mass_cap_kg
    for index in range(1, model.nbody):
        inertia = np.diag(model.body_inertia[index])
        assert is_physical(inertia)
    for index in range(model.njnt):
        if model.jnt_type[index] == mujoco.mjtJoint.mjJNT_HINGE:
            assert model.jnt_limited[index]
            assert model.jnt_range[index, 0] < model.jnt_range[index, 1]
    assert np.all(model.actuator_forcerange[:, 1] > 0)
    assert model.opt.timestep == pytest.approx(PHYSICS_TIMESTEP_S)
    assert PHYSICS_TIMESTEP_S * DECIMATION == pytest.approx(
        1.0 / robot.policy.control_hz
    )


def test_generator_has_no_drift():
    assert check_model() == []
    again = robot_xml()
    assert again == ROBOT_XML.read_text(encoding="utf-8")


def test_shells_do_not_change_foot_or_leg_length(tmp_path: Path):
    robot = load_robot()
    manifest = {
        "links": [
            {
                "name": "fl_thigh",
                "collisions": [
                    {
                        "name": "fl_thigh_geom",
                        "shape": "capsule",
                        "size": [0.028],
                        "fromto": [0, 0, 0, 0, 0, -robot.thigh_m],
                    },
                    {
                        "name": "fl_thigh_shell",
                        "shape": "capsule",
                        "size": [0.08],
                        "fromto": [0, 0, 0, 0, 0, -robot.thigh_m],
                        "role": "shell",
                    },
                ],
            }
        ],
        "shells": [
            {
                "name": "fl_thigh_cover",
                "link": "fl_thigh",
                "covers": "legs",
                "mass": 0.05,
                "com": [0.0, 0.0, -0.04],
                "included_in_link_inertial": False,
            }
        ],
    }
    path = tmp_path / "robot_model.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    loaded, model = load_model(path)
    thigh = model.bodies["fl_thigh"]
    assert thigh.inertial.mass == pytest.approx(0.58 + 0.05)
    assert all(
        "shell" not in geom.name and geom.role != "shell"
        for body in model.bodies.values()
        for geom in body.geoms
    )
    foot = model.bodies["fl_foot"]
    assert foot.geoms[0].size[0] == pytest.approx(loaded.foot_diameter_m / 2.0)
    assert model.bodies["fl_shank"].pos[2] == pytest.approx(-loaded.thigh_m)
    assert foot.pos[2] == pytest.approx(-loaded.shank_m)


def test_cad_manifest_is_loaded_and_shells_are_not_added_again():
    robot, model = load_model()
    assert model.shell_mass_included
    assert model.shells == []
    assert model.assembled_mass_kg == pytest.approx(10.33112937, abs=1e-6)
    assert model.shell_mass_kg == pytest.approx(1.18432686, abs=1e-6)
    assert folded_mass(model) == pytest.approx(model.assembled_mass_kg, rel=1e-6)
    assert Path(model.source).name == "robot_model.json"
    assert "cad/export" in model.source.replace("\\", "/")
    assert not MANIFEST_JSON.exists()
    shapes = [geom.shape for body in model.bodies.values() for geom in body.geoms]
    assert "mesh" not in shapes
    foot = next(
        geom
        for body in model.bodies.values()
        for geom in body.geoms
        if geom.name == "fl_foot"
    )
    assert foot.size[0] == pytest.approx(robot.foot_diameter_m / 2.0)
    assert model.bodies["fl_shank"].pos[2] == pytest.approx(-robot.thigh_m)
    assert "fl_hip" in model.bodies
    assert "hip_rear" not in model.bodies
