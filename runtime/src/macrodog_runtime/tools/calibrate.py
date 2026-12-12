# SPDX-License-Identifier: Apache-2.0

"""Run the in-loop sign check and report the result."""

from __future__ import annotations

from macrodog_runtime.app import ControlApp
from macrodog_runtime.control.state_machine import State
from macrodog_runtime.loop import Loop


def calibrate(app: ControlApp, *, max_ticks: int = 80) -> State:
    if app.state is State.BOOT:
        app.boot()
    app.submit(calibrate=True)
    Loop(app, app.clock, app.period_s).run(max_ticks)
    return app.state
