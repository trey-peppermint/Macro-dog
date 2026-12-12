# SPDX-License-Identifier: Apache-2.0
"""Run one workstream's tests when that tree is present.

Usage: run_area.py runtime --path-also contract
       run_area.py sim --path-also runtime contract

Exits 0 when none of the named test directories exist. Does not install or
import a workstream that was not named. Third-party dependencies come from
that workstream's pyproject when it exists. Workspace path dependencies are
put on PYTHONPATH when their source tree is present and are not required
when it is absent.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "compliance"))
import scan  # noqa: E402


@dataclass(frozen=True)
class Area:
    tests: tuple[str, ...]
    packages: tuple[str, ...]
    src: tuple[str, ...]


AREAS = {
    "runtime": Area(("tests/runtime",), ("runtime",), ("runtime/src", "runtime")),
    "contract": Area(("tests/contract",), ("contract",), ("contract/src", "contract")),
    "sim": Area(("tests/sim",), ("sim",), ("sim/src", "sim")),
    "rl": Area(("tests/rl",), ("sim",), ("sim/src", "sim")),
    "cad": Area(("tests/cad",), ("cad",), ("cad", "cad/src")),
}


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def install_third_party(package_dirs: list[str]) -> None:
    specs: list[str] = []
    seen: set[str] = set()
    for rel in package_dirs:
        pyproject = ROOT / rel / "pyproject.toml"
        if not pyproject.is_file():
            continue
        failures = scan.check_dependencies(ROOT, [pyproject])
        if failures:
            raise SystemExit("\n".join(failures))
        role = scan.member_role(rel)
        for spec in scan.project_dependencies(pyproject.read_text(encoding="utf-8")):
            package = scan.normalize_package(spec)
            if not package or package in seen or package in scan.WORKSPACE_PACKAGES:
                continue
            if "file:" in spec or spec.startswith("."):
                continue
            if package in scan.KERNEL_PACKAGES and role != "cad":
                continue
            seen.add(package)
            specs.append(spec)
    if not specs:
        return
    # The default Linux torch wheel pulls Triton. Importing that on a CPU
    # runner segfaults. These jobs set no GPU, so torch comes from the CPU index.
    torch_specs = [spec for spec in specs if scan.normalize_package(spec) == "torch"]
    other_specs = [spec for spec in specs if scan.normalize_package(spec) != "torch"]
    if other_specs:
        print("Installing " + ", ".join(other_specs))
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                *other_specs,
            ]
        )
    if torch_specs:
        print("Installing " + ", ".join(torch_specs) + " (CPU wheel)")
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--index-url",
                "https://download.pytorch.org/whl/cpu",
                *torch_specs,
            ]
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("areas", nargs="+", choices=sorted(AREAS))
    parser.add_argument(
        "--path-also",
        nargs="+",
        default=[],
        choices=sorted(AREAS),
        help="Source trees to add to PYTHONPATH without installing them.",
    )
    parser.add_argument("--nightly", action="store_true")
    args = parser.parse_args(argv)

    test_dirs: list[str] = []
    package_dirs: list[str] = []
    src_dirs: list[str] = []
    for name in args.areas:
        area = AREAS[name]
        test_dirs.extend(area.tests)
        package_dirs.extend(area.packages)
        src_dirs.extend(area.src)
    for name in args.path_also:
        src_dirs.extend(AREAS[name].src)

    existing = [rel for rel in _unique(test_dirs) if (Path.cwd() / rel).is_dir()]
    if not existing:
        print("No tests for this job in the checkout.")
        return 0

    install_third_party(_unique(package_dirs))
    env = os.environ.copy()
    pythonpath = [
        str((Path.cwd() / rel).resolve())
        for rel in _unique(src_dirs)
        if (Path.cwd() / rel).is_dir()
    ]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    if pythonpath:
        env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    marker = "not hil" if args.nightly else "not slow and not nightly and not hil"
    command = [sys.executable, "-m", "pytest", *existing, "-q", "-m", marker]
    print("Running " + " ".join(command))
    return subprocess.call(command, env=env)


if __name__ == "__main__":
    sys.exit(main())
