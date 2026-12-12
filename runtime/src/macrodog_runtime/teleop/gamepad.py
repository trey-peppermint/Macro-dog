# SPDX-License-Identifier: Apache-2.0

"""Gamepad mapping. evdev is optional; pygame is not used."""

from __future__ import annotations

from macrodog_runtime.teleop.messages import OperatorCommand

# Linux input codes. Kept numeric so tests do not import evdev.
ABS_X = 0x00
ABS_Y = 0x01
ABS_RX = 0x03
BTN_SOUTH = 0x130
BTN_EAST = 0x131
BTN_NORTH = 0x133
BTN_WEST = 0x134
BTN_TR = 0x137
BTN_SELECT = 0x13A
BTN_START = 0x13B


def command_from_axes(
    *,
    left_x: float,
    left_y: float,
    right_x: float,
    buttons: set[int],
    timestamp_s: float = 0.0,
) -> OperatorCommand:
    """Left stick is vx/vy, right stick is yaw. A gamepad e-stop is not the hardware e-stop."""

    return OperatorCommand(
        vx=_stick(-left_y) * 1.0,
        vy=_stick(-left_x) * 0.5,
        yaw=_stick(right_x) * 1.0,
        request_stand=BTN_SOUTH in buttons,
        request_walk=BTN_NORTH in buttons,
        request_sit=BTN_EAST in buttons,
        request_calibrate=BTN_WEST in buttons,
        estop=BTN_TR in buttons,
        reset=BTN_SELECT in buttons,
        ack=BTN_START in buttons,
        timestamp_s=timestamp_s,
        gait="trot",
    )


def _stick(value: float) -> float:
    if abs(value) < 0.08:
        return 0.0
    return max(-1.0, min(1.0, value))


class GamepadReader:
    """Non-blocking evdev reader. Missing devices leave the last command unchanged."""

    def __init__(self, device_path: str) -> None:
        self.device_path = device_path
        self._device = None
        self._axes = {ABS_X: 0.0, ABS_Y: 0.0, ABS_RX: 0.0}
        self._buttons: set[int] = set()
        self._span = 32767.0

    def open(self) -> bool:
        if not self.device_path:
            return False
        try:
            import evdev
        except ImportError:
            return False
        try:
            self._device = evdev.InputDevice(self.device_path)
            self._device.grab()
        except OSError:
            self._device = None
            return False
        return True

    def poll(self, timestamp_s: float) -> OperatorCommand | None:
        if self._device is None:
            return None
        import select

        readable, _, _ = select.select([self._device.fd], [], [], 0.0)  # type: ignore[attr-defined]
        if readable:
            for event in self._device.read():  # type: ignore[attr-defined]
                if event.type == 3:  # EV_ABS
                    self._axes[event.code] = event.value / self._span
                elif event.type == 1:  # EV_KEY
                    if event.value:
                        self._buttons.add(event.code)
                    else:
                        self._buttons.discard(event.code)
        return command_from_axes(
            left_x=self._axes.get(ABS_X, 0.0),
            left_y=self._axes.get(ABS_Y, 0.0),
            right_x=self._axes.get(ABS_RX, 0.0),
            buttons=set(self._buttons),
            timestamp_s=timestamp_s,
        )
