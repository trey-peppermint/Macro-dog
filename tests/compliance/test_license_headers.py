# SPDX-License-Identifier: Apache-2.0
"""SPDX Apache-2.0 header check. The checker lives in this repo."""

from __future__ import annotations

from pathlib import Path

import scan


def test_repo_source_files_carry_apache_header() -> None:
    failures = scan.check_headers(scan.repo_root())
    assert failures == []


def test_header_checker_accepts_spdx_after_shebang(tmp_path: Path) -> None:
    source = tmp_path / "tool.py"
    source.write_text(
        "#!/usr/bin/env python3\n# SPDX-License-Identifier: Apache-2.0\nvalue = 1\n",
        encoding="utf-8",
    )
    assert scan.check_headers(tmp_path, [source]) == []


def test_header_checker_flags_a_missing_header(tmp_path: Path) -> None:
    source = tmp_path / "mod.py"
    source.write_text("value = 1\n", encoding="utf-8")
    failures = scan.check_headers(tmp_path, [source])
    assert len(failures) == 1
    assert "missing SPDX-License-Identifier: Apache-2.0" in failures[0]


def test_header_checker_rejects_a_different_identifier(tmp_path: Path) -> None:
    source = tmp_path / "mod.py"
    source.write_text("# SPDX-License-Identifier: MIT\nvalue = 1\n", encoding="utf-8")
    failures = scan.check_headers(tmp_path, [source])
    assert len(failures) == 1
    assert "MIT" in failures[0]
