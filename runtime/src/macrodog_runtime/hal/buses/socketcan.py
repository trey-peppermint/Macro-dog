# SPDX-License-Identifier: Apache-2.0

"""Linux SocketCAN from the standard library. python-can is not used."""

from __future__ import annotations

import socket
from collections.abc import Callable

from macrodog_runtime.hal.buses.robstride import pack_frame, unpack_frame

SocketFactory = Callable[[str], "CanSocket"]


class CanSocket:
    """A bound RAW CAN socket, or a test double with the same three methods."""

    def send(self, data: bytes) -> None: ...

    def recv(self, size: int) -> bytes: ...

    def close(self) -> None: ...


class LinuxCanSocket:
    def __init__(self, interface: str) -> None:
        self._sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self._sock.setblocking(False)
        self._sock.bind((interface,))

    def send(self, data: bytes) -> None:
        self._sock.send(data)

    def recv(self, size: int) -> bytes:
        return self._sock.recv(size)

    def close(self) -> None:
        self._sock.close()


class SocketCANPort:
    """Send and receive one extended frame at a time."""

    def __init__(self, interface: str, factory: SocketFactory | None = None) -> None:
        self.interface = interface
        make = factory if factory is not None else LinuxCanSocket
        self._sock = make(interface)

    def send(self, can_id: int, data: bytes) -> None:
        self._sock.send(pack_frame(can_id, data))

    def drain(self) -> list[tuple[int, bytes]]:
        frames: list[tuple[int, bytes]] = []
        while True:
            try:
                blob = self._sock.recv(16)
            except (BlockingIOError, TimeoutError):
                break
            if len(blob) < 16:
                break
            frames.append(unpack_frame(blob))
        return frames

    def close(self) -> None:
        self._sock.close()
