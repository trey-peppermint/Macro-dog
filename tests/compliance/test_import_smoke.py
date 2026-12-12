# SPDX-License-Identifier: Apache-2.0
"""Import smoke. A workstream package missing from this checkout is skipped."""

from __future__ import annotations

from pathlib import Path

import pytest
import scan


@pytest.mark.parametrize("workstream", scan.WORKSTREAMS, ids=lambda item: item.name)
def test_workstream_imports_when_present(workstream: scan.Workstream) -> None:
    status = scan.import_workstream(scan.repo_root(), workstream)
    if status is scan.ImportStatus.ABSENT:
        pytest.skip(f"{workstream.name} is not in this checkout")
    if status is scan.ImportStatus.MISSING_DEPENDENCY:
        pytest.skip(f"{workstream.name} is present but a dependency is not installed")
    assert status is scan.ImportStatus.IMPORTED


def test_absent_package_is_skipped(tmp_path: Path) -> None:
    status = scan.import_workstream(tmp_path, scan.WORKSTREAMS[0])
    assert status is scan.ImportStatus.ABSENT


def test_present_package_imports(tmp_path: Path) -> None:
    package = tmp_path / "contract" / "src" / "macrodog_contract"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "# SPDX-License-Identifier: Apache-2.0\nVALUE = 1\n",
        encoding="utf-8",
    )
    workstream = scan.WORKSTREAMS[0]
    assert scan.import_workstream(tmp_path, workstream) is scan.ImportStatus.IMPORTED


def test_missing_third_party_dependency_is_reported(tmp_path: Path) -> None:
    package = tmp_path / "cad" / "macrodog_cad"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "# SPDX-License-Identifier: Apache-2.0\n"
        "import macrodog_dependency_not_installed_79e7\n",
        encoding="utf-8",
    )
    workstream = next(item for item in scan.WORKSTREAMS if item.name == "cad")
    status = scan.import_workstream(tmp_path, workstream)
    assert status is scan.ImportStatus.MISSING_DEPENDENCY


def test_syntax_error_in_a_present_package_fails(tmp_path: Path) -> None:
    package = tmp_path / "sim" / "src" / "macrodog_sim"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "# SPDX-License-Identifier: Apache-2.0\n(\n",
        encoding="utf-8",
    )
    workstream = next(item for item in scan.WORKSTREAMS if item.name == "sim")
    with pytest.raises(SyntaxError):
        scan.import_workstream(tmp_path, workstream)
