# SPDX-License-Identifier: Apache-2.0

"""Period-error gate. The 30-minute soak runs on the robot, not in CI."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class JitterReport:
    p99_s: float
    p999_s: float
    max_s: float
    passed: bool


def evaluate_jitter(
    errors_s: list[float],
    *,
    p99_limit_s: float = 0.001,
    p999_limit_s: float = 0.002,
    max_limit_s: float = 0.005,
) -> JitterReport:
    if not errors_s:
        return JitterReport(0.0, 0.0, 0.0, False)
    samples = np.sort(np.abs(np.asarray(errors_s, dtype=float)))
    return JitterReport(
        p99_s=_percentile(samples, 99.0),
        p999_s=_percentile(samples, 99.9),
        max_s=float(samples[-1]),
        passed=(
            _percentile(samples, 99.0) <= p99_limit_s
            and _percentile(samples, 99.9) <= p999_limit_s
            and float(samples[-1]) <= max_limit_s
        ),
    )


def _percentile(sorted_values: np.ndarray, percent: float) -> float:
    if sorted_values.size == 1:
        return float(sorted_values[0])
    position = (percent / 100.0) * (sorted_values.size - 1)
    index = int(round(position))
    index = min(sorted_values.size - 1, max(0, index))
    return float(sorted_values[index])
