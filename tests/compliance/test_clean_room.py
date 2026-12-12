# SPDX-License-Identifier: Apache-2.0
"""Clean-room scan: no copied geometry, no non-commercial markers, no kernel on the robot."""

from __future__ import annotations

from pathlib import Path

import scan


def test_repo_is_clean_room() -> None:
    root = scan.repo_root()
    assert scan.check_clean_room(root) == []
    assert scan.check_dependencies(root) == []


def test_geometry_import_in_cad_fails(tmp_path: Path) -> None:
    source = tmp_path / "cad" / "parts" / "thigh.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "# SPDX-License-Identifier: Apache-2.0\n"
        "def load():\n"
        "    return import_step('vendor.step')\n",
        encoding="utf-8",
    )
    failures = scan.check_clean_room(tmp_path, [source])
    assert any("imports geometry" in failure for failure in failures)


def test_building_from_primitives_is_allowed(tmp_path: Path) -> None:
    source = tmp_path / "cad" / "parts" / "thigh.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "# SPDX-License-Identifier: Apache-2.0\ndef build():\n    return 'box'\n",
        encoding="utf-8",
    )
    assert scan.check_clean_room(tmp_path, [source]) == []


def test_noncommercial_marker_fails(tmp_path: Path) -> None:
    source = tmp_path / "notes.txt"
    marker = b"CC-BY-" + bytes((78, 67))
    source.write_bytes(b"mesh licence " + marker + b"\n")
    failures = scan.check_clean_room(tmp_path, [source])
    assert any("non-commercial" in failure for failure in failures)


def test_rejection_sentence_is_not_a_grant(tmp_path: Path) -> None:
    source = tmp_path / "README.md"
    marker = b"CC BY-" + bytes((78, 67))
    short = b"CC-" + bytes((78, 67))
    source.write_bytes(
        b"No "
        + short
        + b" asset belongs in this repo. Meshes are "
        + marker
        + b"-SA and are not used.\n"
    )
    assert scan.check_clean_room(tmp_path, [source]) == []


def test_third_party_filename_fails(tmp_path: Path) -> None:
    source = tmp_path / "microduck_leg.stl"
    source.write_bytes(b"mesh")
    failures = scan.check_clean_room(tmp_path, [source])
    assert any("third-party" in failure for failure in failures)


def test_runtime_cannot_import_the_cad_kernel(tmp_path: Path) -> None:
    source = tmp_path / "runtime" / "src" / "hal.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        "# SPDX-License-Identifier: Apache-2.0\nimport build123d\n",
        encoding="utf-8",
    )
    failures = scan.check_clean_room(tmp_path, [source])
    assert any("build-time only" in failure for failure in failures)


def test_runtime_pyproject_cannot_depend_on_banned_or_kernel_packages(
    tmp_path: Path,
) -> None:
    _write_exceptions(tmp_path)
    pyproject = tmp_path / "runtime" / "pyproject.toml"
    pyproject.parent.mkdir()
    pyproject.write_text(
        '[project]\nname = "macrodog-runtime"\n'
        'dependencies = ["pygame", "build123d"]\n',
        encoding="utf-8",
    )
    failures = scan.check_dependencies(tmp_path, [pyproject])
    assert any("pygame" in failure for failure in failures)
    assert any("build123d" in failure for failure in failures)


def test_cad_pyproject_may_depend_on_the_listed_kernel(tmp_path: Path) -> None:
    _write_exceptions(tmp_path)
    pyproject = tmp_path / "cad" / "pyproject.toml"
    pyproject.parent.mkdir()
    pyproject.write_text(
        '[project]\nname = "macrodog-cad"\n'
        'dependencies = ["build123d==0.14.0", "cadquery-ocp-novtk"]\n',
        encoding="utf-8",
    )
    assert scan.check_dependencies(tmp_path, [pyproject]) == []


def test_lockfile_kernel_is_allowed_only_through_cad(tmp_path: Path) -> None:
    _write_exceptions(tmp_path)
    lock = tmp_path / "uv.lock"
    lock.write_text(
        "\n".join(
            [
                "[[package]]",
                'name = "macrodog-cad"',
                'source = { editable = "cad" }',
                'dependencies = [{ name = "build123d" }]',
                "",
                "[[package]]",
                'name = "build123d"',
                "",
                "[[package]]",
                'name = "macrodog-runtime"',
                'source = { editable = "runtime" }',
                'dependencies = [{ name = "build123d" }]',
                "",
            ]
        ),
        encoding="utf-8",
    )
    failures = scan.check_dependencies(tmp_path, [lock])
    assert any("macrodog-runtime" in failure for failure in failures)
    assert not any("macrodog-cad" in failure for failure in failures)


def test_lockfile_rejects_a_banned_package(tmp_path: Path) -> None:
    _write_exceptions(tmp_path)
    lock = tmp_path / "uv.lock"
    lock.write_text('[[package]]\nname = "hypothesis"\n', encoding="utf-8")
    failures = scan.check_dependencies(tmp_path, [lock])
    assert any("hypothesis" in failure for failure in failures)


def _write_exceptions(root: Path) -> None:
    text = (scan.repo_root() / scan.EXCEPTIONS_FILE).read_text(encoding="utf-8")
    (root / scan.EXCEPTIONS_FILE).write_text(text, encoding="utf-8")
