# SPDX-License-Identifier: Apache-2.0
"""The build-time CAD kernel is the only listed weak-copyleft exception."""

from __future__ import annotations

from pathlib import Path

import scan


def test_exceptions_file_is_well_formed() -> None:
    assert scan.check_exceptions(scan.repo_root()) == []


def test_only_the_cad_kernel_is_excepted() -> None:
    entries = scan.load_exceptions(scan.repo_root())
    assert [entry.id for entry in entries] == ["opencascade-build123d"]
    entry = entries[0]
    assert entry.packages == frozenset({"build123d", "cadquery-ocp-novtk"})
    assert entry.spdx == "LGPL-2.1-only WITH OCCT-exception-1.0"
    assert entry.scope == "build-time"
    assert entry.ships_on_robot is False
    assert entry.copied_into_repo is False
    assert entry.packages.isdisjoint(scan.FORBIDDEN_PACKAGES)


def test_robot_shipment_is_rejected(tmp_path: Path) -> None:
    (tmp_path / scan.EXCEPTIONS_FILE).write_text(
        "\n".join(
            [
                "[[exception]]",
                'id = "bad"',
                'name = "ships"',
                'spdx = "LGPL-2.1-only"',
                'scope = "runtime"',
                "ships_on_robot = true",
                "copied_into_repo = true",
                'packages = ["pygame"]',
                'reason = "no"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    failures = scan.check_exceptions(tmp_path)
    assert any("build-time" in failure for failure in failures)
    assert any("ships_on_robot" in failure for failure in failures)
    assert any("copied_into_repo" in failure for failure in failures)
    assert any("pygame" in failure for failure in failures)
