# SPDX-License-Identifier: Apache-2.0

"""Fixed-size operator datagrams. The control loop keeps the newest one."""

from __future__ import annotations

import struct
from dataclasses import dataclass

from macrodog_contract import GAIT_NAMES

_PACK = struct.Struct("<IQfffffBB")


@dataclass
class OperatorCommand:
    vx: float = 0.0
    vy: float = 0.0
    yaw: float = 0.0
    height: float = 0.0
    pitch: float = 0.0
    gait: str = "trot"
    request_stand: bool = False
    request_walk: bool = False
    request_sit: bool = False
    request_calibrate: bool = False
    estop: bool = False
    reset: bool = False
    ack: bool = False
    timestamp_s: float = 0.0
    sequence: int = 0


def pack_command(command: OperatorCommand, time_ns: int) -> bytes:
    gait = GAIT_NAMES.index(command.gait) if command.gait in GAIT_NAMES else 2
    flags = 0
    if command.estop:
        flags |= 1 << 0
    if command.reset:
        flags |= 1 << 1
    if command.ack:
        flags |= 1 << 2
    if command.request_stand:
        flags |= 1 << 3
    if command.request_walk:
        flags |= 1 << 4
    if command.request_sit:
        flags |= 1 << 5
    if command.request_calibrate:
        flags |= 1 << 6
    return _PACK.pack(
        command.sequence & 0xFFFFFFFF,
        time_ns,
        command.vx,
        command.vy,
        command.yaw,
        command.height,
        command.pitch,
        gait,
        flags,
    )


def unpack_command(blob: bytes, timestamp_s: float) -> OperatorCommand:
    if len(blob) != _PACK.size:
        raise ValueError("operator datagram is the wrong size")
    sequence, _time_ns, vx, vy, yaw, height, pitch, gait, flags = _PACK.unpack(blob)
    gait_index = int(gait) if 0 <= int(gait) < len(GAIT_NAMES) else 2
    return OperatorCommand(
        vx=vx,
        vy=vy,
        yaw=yaw,
        height=height,
        pitch=pitch,
        gait=GAIT_NAMES[gait_index],
        request_stand=bool(flags & (1 << 3)),
        request_walk=bool(flags & (1 << 4)),
        request_sit=bool(flags & (1 << 5)),
        request_calibrate=bool(flags & (1 << 6)),
        estop=bool(flags & (1 << 0)),
        reset=bool(flags & (1 << 1)),
        ack=bool(flags & (1 << 2)),
        timestamp_s=timestamp_s,
        sequence=sequence,
    )
