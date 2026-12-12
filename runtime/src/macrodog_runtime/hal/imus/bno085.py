# SPDX-License-Identifier: Apache-2.0

"""BNO085 footprint cross-check.

Parses the SH-2 game-rotation report. The result is compared with the
LSM6DSV16X and is not a locomotion observation.
"""

from __future__ import annotations

import struct

import numpy as np

from macrodog_runtime.hal.imus.fusion import quat_normalize

GAME_ROTATION_VECTOR = 0x08
_Q_POINT = 16384.0


def parse_game_rotation(payload: bytes) -> np.ndarray:
    """Decode a game-rotation report into a wxyz quaternion."""

    if len(payload) < 12 or payload[0] != GAME_ROTATION_VECTOR:
        raise ValueError("expected a BNO085 game rotation vector report")
    imag_i, imag_j, imag_k, real = struct.unpack_from("<hhhh", payload, 4)
    quat = np.array([real, imag_i, imag_j, imag_k], dtype=float) / _Q_POINT
    return quat_normalize(quat)


def shtp_packet(channel: int, payload: bytes, sequence: int = 0) -> bytes:
    length = len(payload) + 4
    header = struct.pack("<HBB", length, channel & 0x7F, sequence & 0xFF)
    return header + payload


def parse_shtp(packet: bytes) -> tuple[int, bytes]:
    if len(packet) < 4:
        raise ValueError("SHTP packet is shorter than its header")
    length = struct.unpack_from("<H", packet, 0)[0] & 0x7FFF
    channel = packet[2]
    payload = packet[4:length]
    return channel, payload
