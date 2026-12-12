# SPDX-License-Identifier: Apache-2.0

"""Sidecar devices. None of these enter the locomotion observation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class PeripheralHealth:
    name: str
    ok: bool
    detail: str


class Peripheral(Protocol):
    name: str
    affects_locomotion: bool

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def health(self) -> PeripheralHealth: ...


class BodyStub:
    """Tail stays a mount. The head bus is actuated outside the locomotion action."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.affects_locomotion = False
        self.joint_names: tuple[str, ...] = ()
        self._running = False

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False

    def health(self) -> PeripheralHealth:
        return PeripheralHealth(self.name, True, "mount only")
