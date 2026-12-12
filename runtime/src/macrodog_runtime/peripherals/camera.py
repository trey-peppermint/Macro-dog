# SPDX-License-Identifier: Apache-2.0

"""Orbbec depth capture on the front visor.

Frames are available to a sidecar through ``capture``. They are not an
observation term. The Orbbec SDK is not imported.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from macrodog_runtime.peripherals.base import PeripheralHealth


@dataclass(frozen=True)
class DepthFrame:
    timestamp_s: float
    width: int
    height: int
    encoding: str
    mount: str
    payload: bytes | None


class OrbbecVisorCapture:
    mount = "front_visor"
    vendor = "orbbec"
    affects_locomotion = False

    def __init__(self, opener: Callable[[], DepthFrame | None] | None = None) -> None:
        self.name = "orbbec_visor"
        self._opener = opener
        self._running = False

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False

    def capture(self) -> DepthFrame | None:
        if not self._running or self._opener is None:
            return None
        frame = self._opener()
        if frame is None:
            return None
        if frame.mount != self.mount:
            raise RuntimeError("visor capture returned a frame from another mount")
        return frame

    def health(self) -> PeripheralHealth:
        if self._opener is None:
            return PeripheralHealth(self.name, True, "hook installed, no device opened")
        return PeripheralHealth(self.name, self._running, "front visor")
