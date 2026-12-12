# SPDX-License-Identifier: Apache-2.0

"""Fixed-size tick record. The control loop packs bytes and does not format text."""

from __future__ import annotations

import struct

import numpy as np

MAGIC = 0x4D444F47
VERSION = 2

_HEADER = struct.Struct("<IIIQBB")


def record_size(obs_size: int, action_size: int) -> int:
    floats = obs_size + action_size + action_size * 4 + 3 + 3 + 3
    return _HEADER.size + floats * 4


def pack_tick(
    *,
    sequence: int,
    time_ns: int,
    state: int,
    enabled: bool,
    observation: np.ndarray,
    action: np.ndarray,
    position: np.ndarray,
    velocity: np.ndarray,
    torque: np.ndarray,
    command_position: np.ndarray,
    gyro: np.ndarray,
    gravity: np.ndarray,
    voltage: float,
    current: float,
    estop_latched: bool = False,
) -> bytes:
    header = _HEADER.pack(
        MAGIC,
        VERSION,
        sequence,
        time_ns,
        state & 0xFF,
        1 if enabled else 0,
    )
    payload = np.concatenate(
        [
            np.asarray(observation, dtype=np.float32).reshape(-1),
            np.asarray(action, dtype=np.float32).reshape(-1),
            np.asarray(position, dtype=np.float32).reshape(-1),
            np.asarray(velocity, dtype=np.float32).reshape(-1),
            np.asarray(torque, dtype=np.float32).reshape(-1),
            np.asarray(command_position, dtype=np.float32).reshape(-1),
            np.asarray(gyro, dtype=np.float32).reshape(-1),
            np.asarray(gravity, dtype=np.float32).reshape(-1),
            np.array([voltage, current, 1.0 if estop_latched else 0.0], dtype=np.float32),
        ]
    )
    return header + payload.tobytes()


def unpack_tick(blob: bytes, obs_size: int, action_size: int) -> dict[str, object]:
    expected = record_size(obs_size, action_size)
    if len(blob) != expected:
        raise ValueError(f"tick record is {len(blob)} bytes, expected {expected}")
    magic, version, sequence, time_ns, state, enabled = _HEADER.unpack_from(blob)
    if magic != MAGIC or version != VERSION:
        raise ValueError("tick record header does not match this runtime")
    floats = np.frombuffer(blob, dtype=np.float32, offset=_HEADER.size)
    cursor = 0

    def take(count: int) -> np.ndarray:
        nonlocal cursor
        piece = floats[cursor : cursor + count].copy()
        cursor += count
        return piece

    return {
        "sequence": sequence,
        "time_ns": time_ns,
        "state": state,
        "enabled": bool(enabled),
        "observation": take(obs_size),
        "action": take(action_size),
        "position": take(action_size),
        "velocity": take(action_size),
        "torque": take(action_size),
        "command_position": take(action_size),
        "gyro": take(3),
        "gravity": take(3),
        "voltage": float(take(1)[0]),
        "current": float(take(1)[0]),
        "estop_latched": bool(take(1)[0] > 0.5),
    }
