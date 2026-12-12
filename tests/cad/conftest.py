# SPDX-License-Identifier: Apache-2.0
"""Put the CAD package and the contract on the path. The workspace root is not installed."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for extra in (ROOT / "cad", ROOT / "contract" / "src"):
    text = str(extra)
    if text not in sys.path:
        sys.path.insert(0, text)

from macrodog_cad.model import build_robot  # noqa: E402


@pytest.fixture(scope="session")
def model():
    return build_robot()
