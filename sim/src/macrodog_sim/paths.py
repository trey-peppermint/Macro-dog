# SPDX-License-Identifier: Apache-2.0

"""Paths inside the sim package and the repository."""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
SIM_ROOT = PACKAGE_ROOT.parents[1]
REPO_ROOT = SIM_ROOT.parent
GENERATED_DIR = SIM_ROOT / "model" / "generated"
ROBOT_XML = SIM_ROOT / "robot.xml"
SCENE_XML = SIM_ROOT / "scene.xml"
SCENES_DIR = SIM_ROOT / "scenes"
ACTUATORS_YAML = SIM_ROOT / "actuators.yaml"
CONTACT_YAML = SIM_ROOT / "contact.yaml"
MANIFEST_JSON = GENERATED_DIR / "robot_model.json"
CAD_MANIFEST = REPO_ROOT / "cad" / "export" / "robot_model.json"
