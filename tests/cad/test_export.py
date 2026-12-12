# SPDX-License-Identifier: Apache-2.0
"""CLI export and the committed sim manifest."""

from __future__ import annotations

import json
from pathlib import Path

from macrodog_cad.cli import main
from macrodog_cad.manifest import SCHEMA_VERSION, build_manifest

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "cad" / "export" / "robot_model.json"


def test_check_command(model):
    assert main(["check"]) == 0
    assert model.shell_mass_kg > 0.0


def test_stl_and_step(model, tmp_path):
    code = main(
        [
            "export",
            "visor",
            "--format",
            "stl,step",
            "--out",
            str(tmp_path),
            "--unit",
            "mm",
        ]
    )
    assert code == 0
    stl = tmp_path / "visor.stl"
    step = tmp_path / "visor.step"
    assert stl.stat().st_size > 80
    text = step.read_text(encoding="utf-8", errors="replace")
    assert text.startswith("ISO-10303-21")
    assert "MILLI" in text.upper() or "MM" in text.upper()
    metre = main(
        [
            "export",
            "spine_tube_0",
            "--format",
            "stl",
            "--out",
            str(tmp_path),
            "--unit",
            "m",
        ]
    )
    assert metre == 0
    assert (tmp_path / "spine_tube_0_m.stl").stat().st_size > 80
    # The tube is a structural part longer than the printer bed, exported in metres.
    tube = next(part for part in model.parts if part.name == "spine_tube_0")
    assert max(tube.solid.bounding_box().size) > max(model.params.shell_bed_mm)


def test_manifest_matches_the_model(model):
    data = build_manifest(model)
    assert data["schema_version"] == SCHEMA_VERSION
    assert data["policy_joints"] == list(model.policy_joint_names())
    assert data["shell_mass_kg"] > 0.0
    assert abs(data["shell_mass_kg"] - model.shell_mass_kg) < 1.0e-6
    assert abs(data["mass_kg"] - model.mass_kg) < 1.0e-6
    assert data["frames"]["knee_right_hand_axis"] == [0.0, -1.0, 0.0]
    assert data["actuators"]["armature_kg_m2"] is None
    assert data["actuators"]["count"] == 12
    assert data["interfaces"]["hip_yaw"].startswith("bolt-on")
    assert data["interfaces"]["ankle"].startswith("bolt-on")
    assert data["export"]["meshes_committed"] is False
    cosmetic = 0.0
    for link, record in zip(model.links, data["links"], strict=True):
        assert record["inertial"]["source"] == "cad"
        assert abs(record["inertial"]["mass_kg"] - link.mass_kg) < 1.0e-6
        breakdown = sum(item["mass_kg"] for item in record["mass_breakdown"])
        assert abs(breakdown - link.mass_kg) < 1.0e-5
        cosmetic += sum(
            item["mass_kg"] for item in record["mass_breakdown"] if item["cosmetic"]
        )
    assert abs(cosmetic - model.shell_mass_kg) < 1.0e-4


def test_committed_manifest(model):
    committed = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert committed["schema_version"] == SCHEMA_VERSION
    assert committed["policy_joints"] == list(JOINTS(model))
    assert committed["parameter_sha256"] == model.params.sha256
    assert abs(committed["mass_kg"] - model.mass_kg) < 1.0e-4
    assert abs(committed["shell_mass_kg"] - model.shell_mass_kg) < 1.0e-4
    assert committed["shell_mass_kg"] > 0.0
    by_name = {record["name"]: record for record in committed["links"]}
    for link in model.links:
        record = by_name[link.name]
        assert record["inertial"]["source"] == "cad"
        assert abs(record["inertial"]["mass_kg"] - link.mass_kg) < 1.0e-4
        shell = sum(
            item["mass_kg"] for item in record["mass_breakdown"] if item["cosmetic"]
        )
        assert shell <= record["inertial"]["mass_kg"] + 1.0e-6


def JOINTS(model):
    return model.policy_joint_names()
