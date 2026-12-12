# SPDX-License-Identifier: Apache-2.0
"""Path filters and the area runner do not require absent workstreams."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import scan


def _load(name: str):
    path = scan.repo_root() / ".github" / "workflows" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_docs_only_change_runs_no_area_job() -> None:
    changed = _load("changed_paths")
    selected = changed.select(["docs/ARCHITECTURE.md", "README.md"])
    assert selected == {"runtime": False, "sim": False, "rl": False, "cad": False}


def test_runtime_change_does_not_require_cad() -> None:
    changed = _load("changed_paths")
    selected = changed.select(["runtime/src/macrodog_runtime/loop.py"])
    assert selected["runtime"] is True
    assert selected["sim"] is True
    assert selected["cad"] is False
    assert selected["rl"] is False


def test_cad_change_does_not_require_runtime_or_sim() -> None:
    changed = _load("changed_paths")
    selected = changed.select(["cad/macrodog_cad/parts/thigh.py"])
    assert selected == {"runtime": False, "sim": False, "rl": False, "cad": True}


def test_params_change_runs_cad_only() -> None:
    changed = _load("changed_paths")
    selected = changed.select(["params/robot.toml"])
    assert selected["cad"] is True
    assert selected["runtime"] is False
    assert selected["sim"] is False


def test_lockfile_runs_every_area() -> None:
    changed = _load("changed_paths")
    selected = changed.select(["uv.lock"])
    assert all(selected.values())


def test_placeholder_members_do_not_enable_area_jobs(tmp_path: Path) -> None:
    changed = _load("changed_paths")
    for name in ("cad", "runtime", "sim"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "pyproject.toml").write_text("", encoding="utf-8")
    (tmp_path / "contract" / "src" / "macrodog_contract").mkdir(parents=True)
    gated = changed.gate(["uv.lock"], tmp_path)
    assert gated == {"runtime": False, "sim": False, "rl": False, "cad": False}


def test_area_job_runs_when_its_package_is_present(tmp_path: Path) -> None:
    changed = _load("changed_paths")
    (tmp_path / "runtime" / "src" / "macrodog_runtime").mkdir(parents=True)
    gated = changed.gate(["runtime/src/macrodog_runtime/loop.py"], tmp_path)
    assert gated["runtime"] is True
    assert gated["sim"] is False
    assert gated["cad"] is False
    assert gated["rl"] is False


def test_contract_change_skips_cad() -> None:
    changed = _load("changed_paths")
    selected = changed.select(["contract/src/macrodog_contract/schema.py"])
    assert selected["runtime"] is True
    assert selected["sim"] is True
    assert selected["rl"] is True
    assert selected["cad"] is False


def test_path_also_accepts_the_workflow_command(tmp_path: Path) -> None:
    script = scan.repo_root() / ".github" / "workflows" / "run_area.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "sim",
            "--path-also",
            "runtime",
            "contract",
        ],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "No tests" in proc.stdout


def test_area_runner_succeeds_when_tests_are_absent(tmp_path: Path) -> None:
    script = scan.repo_root() / ".github" / "workflows" / "run_area.py"
    proc = subprocess.run(
        [sys.executable, str(script), "runtime", "sim", "rl", "cad", "contract"],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "No tests" in proc.stdout
