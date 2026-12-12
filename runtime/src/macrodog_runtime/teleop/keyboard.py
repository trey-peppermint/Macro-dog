# SPDX-License-Identifier: Apache-2.0

"""Keyboard source with the same operator message as the gamepad."""

from __future__ import annotations

from macrodog_runtime.teleop.messages import OperatorCommand


def command_from_key(key: str, current: OperatorCommand) -> OperatorCommand:
    command = OperatorCommand(
        vx=current.vx,
        vy=current.vy,
        yaw=current.yaw,
        height=current.height,
        pitch=current.pitch,
        gait=current.gait,
        timestamp_s=current.timestamp_s,
    )
    if key == "w":
        command.request_walk = True
    elif key == "s":
        command.request_stand = True
    elif key == "x":
        command.request_sit = True
    elif key == "c":
        command.request_calibrate = True
    elif key == "e":
        command.estop = True
    elif key == "r":
        command.reset = True
    elif key == "a":
        command.ack = True
    elif key == "i":
        command.vx = min(1.0, current.vx + 0.1)
    elif key == "k":
        command.vx = max(-1.0, current.vx - 0.1)
    elif key == "j":
        command.vy = min(0.5, current.vy + 0.1)
    elif key == "l":
        command.vy = max(-0.5, current.vy - 0.1)
    elif key == "u":
        command.yaw = min(1.0, current.yaw + 0.1)
    elif key == "o":
        command.yaw = max(-1.0, current.yaw - 0.1)
    elif key == " ":
        command.vx = 0.0
        command.vy = 0.0
        command.yaw = 0.0
    return command
