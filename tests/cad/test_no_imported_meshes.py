# SPDX-License-Identifier: Apache-2.0
"""The CAD tree stays original geometry. No imported meshes."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAD = ROOT / "cad"

FORBIDDEN = (
    "import_step",
    "import_stl",
    "import_brep",
    "import_iges",
    "import_mesh",
    "read_stl",
)
MESH_SUFFIXES = {".stl", ".step", ".stp", ".brep", ".3mf", ".obj", ".ply"}


def test_sources_do_not_import_meshes():
    offenders = []
    for path in CAD.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for token in FORBIDDEN:
            if token in text:
                offenders.append(f"{path.relative_to(ROOT)} contains {token}")
    assert offenders == []


def test_no_committed_meshes():
    found = [
        path.relative_to(ROOT).as_posix()
        for path in CAD.rglob("*")
        if path.suffix.lower() in MESH_SUFFIXES and path.is_file()
    ]
    assert found == []
