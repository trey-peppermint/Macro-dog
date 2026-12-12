# SPDX-License-Identifier: Apache-2.0
"""Decide which path-filtered CI jobs a diff should run.

A job is skipped when its paths did not change, so a pull request that only
touches one workstream does not require the others to be in the checkout.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PREFIXES = {
    "runtime": (
        "runtime/",
        "tests/runtime/",
        "contract/",
        "tests/contract/",
        "policies/",
    ),
    "sim": (
        "sim/",
        "tests/sim/",
        "runtime/",
        "tests/runtime/",
        "contract/",
        "tests/contract/",
    ),
    "rl": (
        "sim/",
        "tests/rl/",
        "contract/",
        "tests/contract/",
    ),
    "cad": (
        "cad/",
        "tests/cad/",
        "params/",
    ),
}
EXACT = ("uv.lock", "pyproject.toml")


def select(files: list[str]) -> dict[str, bool]:
    def hit(prefixes: tuple[str, ...]) -> bool:
        return any(name in EXACT or name.startswith(prefixes) for name in files)

    return {key: hit(prefixes) for key, prefixes in PREFIXES.items()}


# Placeholder pyproject files do not count. The job runs only when the
# importable package or its tests are in this checkout.
PRESENT = {
    "runtime": (
        "runtime/src/macrodog_runtime",
        "runtime/macrodog_runtime",
        "tests/runtime",
        "tests/contract",
    ),
    "sim": (
        "sim/src/macrodog_sim",
        "sim/macrodog_sim",
        "tests/sim",
    ),
    "rl": (
        "sim/src/macrodog_sim",
        "sim/macrodog_sim",
        "tests/rl",
    ),
    "cad": (
        "cad/macrodog_cad",
        "cad/src/macrodog_cad",
        "tests/cad",
    ),
}


def workstream_present(root: Path) -> dict[str, bool]:
    def has(rels: tuple[str, ...]) -> bool:
        return any((root / rel).is_dir() for rel in rels)

    return {key: has(rels) for key, rels in PRESENT.items()}


def gate(files: list[str], root: Path) -> dict[str, bool]:
    chosen = select(files)
    present = workstream_present(root)
    return {key: chosen[key] and present[key] for key in chosen}


def diff_files(root: Path, base: str) -> list[str]:
    proc = subprocess.run(
        ["git", "diff", "--name-only", base, "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return [line for line in proc.stdout.splitlines() if line]


def main() -> int:
    event = os.environ.get("GITHUB_EVENT_NAME", "")
    base = ""
    if event == "pull_request":
        base = os.environ.get("PR_BASE_SHA", "")
    elif event == "push":
        before = os.environ.get("GITHUB_BEFORE", "")
        if before and set(before) != {"0"}:
            base = before
    root = Path(__file__).resolve().parents[2]
    if base:
        files = diff_files(root, base)
    else:
        # Manual runs and the first push consider every area, then drop
        # areas whose package is not in this checkout.
        files = ["uv.lock"]
    chosen = gate(files, root)
    print(f"Changed files: {len(files)}")
    for key, value in chosen.items():
        print(f"{key}={str(value).lower()}")
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as handle:
            for key, value in chosen.items():
                handle.write(f"{key}={str(value).lower()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
