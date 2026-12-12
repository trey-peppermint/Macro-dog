# SPDX-License-Identifier: Apache-2.0

"""Real and virtual clocks. Mock and lockstep sim never sleep on the wall clock."""

from __future__ import annotations

import time
from typing import Protocol


class Clock(Protocol):
    def monotonic(self) -> float: ...

    def sleep_until(self, deadline_s: float) -> None: ...


class RealClock:
    """Wall-monotonic clock for hardware mode."""

    def monotonic(self) -> float:
        return time.monotonic()

    def sleep_until(self, deadline_s: float) -> None:
        delay = deadline_s - time.monotonic()
        if delay > 0.0:
            time.sleep(delay)


class VirtualClock:
    """Deterministic clock. Time moves only when the loop sleeps or a test advances it."""

    def __init__(self) -> None:
        self.now = 0.0
        self.stall_s = 0.0
        self.pending_stall = 0.0

    def monotonic(self) -> float:
        return self.now

    def advance(self, dt_s: float) -> None:
        self.now += dt_s

    def sleep_until(self, deadline_s: float) -> None:
        if self.now < deadline_s:
            self.now = deadline_s
        extra = self.pending_stall + self.stall_s
        self.pending_stall = 0.0
        self.now += extra
