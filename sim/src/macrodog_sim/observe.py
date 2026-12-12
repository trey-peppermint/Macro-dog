# SPDX-License-Identifier: Apache-2.0

"""Build the version-1 observation through the contract assembler."""

from __future__ import annotations

import numpy as np
from macrodog_contract import ObservationLayout, assemble_observation


def flat_observation(terms: dict[str, np.ndarray], layout: ObservationLayout) -> np.ndarray:
    """Place terms in layout order. Missing or extra terms fail in the contract."""

    packed = {name: np.asarray(value, dtype=float).reshape(-1) for name, value in terms.items()}
    return np.asarray(assemble_observation(packed, layout), dtype=np.float64)
