# SPDX-License-Identifier: Apache-2.0

"""RS02 extended-CAN frames.

The layout follows the RobStride motion-control frame: a 5-bit type, a
16-bit extra field, and an 8-bit motor id. Torque rides in the extra field.
Position, velocity, kp, and kd ride in the 8-byte payload. There is no
opcode that forwards motor power. Power stays on the central PDB.
"""

from __future__ import annotations

import math
import struct

COMM_MOTION = 1
COMM_FEEDBACK = 2
COMM_ENABLE = 3
COMM_STOP = 4
COMM_SET_ZERO = 6

COMMAND_TYPES = (COMM_MOTION, COMM_FEEDBACK, COMM_ENABLE, COMM_STOP, COMM_SET_ZERO)

HOST_ID = 0xFD

POS_MIN, POS_MAX = -12.57, 12.57
VEL_MIN, VEL_MAX = -44.0, 44.0
TORQUE_MIN, TORQUE_MAX = -17.0, 17.0
KP_MIN, KP_MAX = 0.0, 500.0
KD_MIN, KD_MAX = 0.0, 5.0

FAULT_UNDERVOLTAGE = 1 << 0
FAULT_OVERCURRENT = 1 << 1
FAULT_OVERTEMP = 1 << 2
FAULT_ENCODER = 1 << 3
FAULT_HALL = 1 << 4
FAULT_UNCALIBRATED = 1 << 5

_FRAME = struct.Struct("=IB3x8s")
CAN_EFF_FLAG = 0x80000000
CAN_EFF_MASK = 0x1FFFFFFF


def float_to_uint(value: float, low: float, high: float, bits: int = 16) -> int:
    span = high - low
    clamped = min(high, max(low, value))
    raw = (clamped - low) * ((1 << bits) - 1) / span
    return int(math.floor(raw + 0.5))


def uint_to_float(raw: int, low: float, high: float, bits: int = 16) -> float:
    span = high - low
    return low + raw * span / ((1 << bits) - 1)


def motion_can_id(motor_id: int, torque_nm: float) -> int:
    torque = float_to_uint(torque_nm, TORQUE_MIN, TORQUE_MAX)
    return (COMM_MOTION << 24) | (torque << 8) | (motor_id & 0xFF)


def feedback_can_id(motor_id: int, fault: int = 0) -> int:
    return (COMM_FEEDBACK << 24) | ((fault & 0x3F) << 16) | ((motor_id & 0xFF) << 8) | HOST_ID


def _payload(position: float, velocity: float, kp: float, kd: float) -> bytes:
    words = (
        float_to_uint(position, POS_MIN, POS_MAX),
        float_to_uint(velocity, VEL_MIN, VEL_MAX),
        float_to_uint(kp, KP_MIN, KP_MAX),
        float_to_uint(kd, KD_MIN, KD_MAX),
    )
    return struct.pack(">HHHH", *words)


def encode_motion(motor_id: int, position: float, velocity: float, kp: float, kd: float, torque: float) -> tuple[int, bytes]:
    return motion_can_id(motor_id, torque), _payload(position, velocity, kp, kd)


def encode_enable(motor_id: int) -> tuple[int, bytes]:
    return (COMM_ENABLE << 24) | (motor_id & 0xFF), bytes(8)


def encode_stop(motor_id: int) -> tuple[int, bytes]:
    return (COMM_STOP << 24) | (motor_id & 0xFF), bytes(8)


def encode_zero(motor_id: int) -> tuple[int, bytes]:
    data = bytearray(8)
    data[0] = 1
    return (COMM_SET_ZERO << 24) | (motor_id & 0xFF), bytes(data)


def decode_feedback(can_id: int, data: bytes) -> dict[str, float | int] | None:
    if len(data) < 8:
        return None
    comm = (can_id >> 24) & 0x1F
    if comm != COMM_FEEDBACK:
        return None
    position, velocity, torque, temp = struct.unpack(">HHHH", data[:8])
    return {
        "motor_id": (can_id >> 8) & 0xFF,
        "fault": (can_id >> 16) & 0x3F,
        "position_rad": uint_to_float(position, POS_MIN, POS_MAX),
        "velocity_rad_s": uint_to_float(velocity, VEL_MIN, VEL_MAX),
        "torque_nm": uint_to_float(torque, TORQUE_MIN, TORQUE_MAX),
        "temperature_c": temp / 10.0,
    }


def pack_frame(can_id: int, data: bytes) -> bytes:
    payload = data.ljust(8, b"\x00")[:8]
    return _FRAME.pack(can_id | CAN_EFF_FLAG, min(len(data), 8), payload)


def unpack_frame(blob: bytes) -> tuple[int, bytes]:
    can_id, length, data = _FRAME.unpack(blob)
    return can_id & CAN_EFF_MASK, data[:length]
