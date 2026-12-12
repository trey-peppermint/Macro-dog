# SPDX-License-Identifier: Apache-2.0

"""Fixed-period scheduler. Mock and lockstep sim use the virtual clock."""

from __future__ import annotations

from macrodog_runtime.clock import Clock


class Loop:
    def __init__(self, app: object, clock: Clock, period_s: float) -> None:
        self.app = app
        self.clock = clock
        self.period_s = period_s
        self.deadline = clock.monotonic()
        self.errors: list[float] = []

    def run(self, ticks: int | None = None) -> None:
        count = 0
        while ticks is None or count < ticks:
            wake = self.clock.monotonic()
            lateness = wake - self.deadline
            self.errors.append(lateness)
            self.app.tick(lateness_s=max(0.0, lateness))  # type: ignore[attr-defined]
            self.deadline += self.period_s
            now = self.clock.monotonic()
            if now < self.deadline:
                self.clock.sleep_until(self.deadline)
            elif now - self.deadline > self.period_s:
                self.deadline = now
            count += 1
            if ticks is None and getattr(self.app, "stop_requested", False):
                return
