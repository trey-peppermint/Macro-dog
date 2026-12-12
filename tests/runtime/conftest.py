# SPDX-License-Identifier: Apache-2.0

"""Put the contract and the runtime on the path without installing the workspace."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "contract" / "src"))
sys.path.insert(0, str(ROOT / "runtime" / "src"))


def make_app(**kwargs):
    from macrodog_runtime.app import ControlApp

    return ControlApp(mode="mock", **kwargs)
