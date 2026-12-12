# SPDX-License-Identifier: Apache-2.0

"""Pack voltage and current from the central PDB monitor.

The INA228-class register map is the public TI datasheet. The runtime reads
one pack, not a daisy chain of actuator bus voltages.
"""

from __future__ import annotations

VBUS_REGISTER = 0x05
CURRENT_REGISTER = 0x07
VBUS_LSB_V = 195.3125e-6


class I2CTransfer:
    def read(self, address: int, register: int, length: int) -> bytes: ...

    def write(self, address: int, register: int, data: bytes) -> None: ...


def decode_vbus(raw: bytes) -> float:
    if len(raw) < 3:
        raise ValueError("INA228 VBUS register is 3 bytes")
    word = int.from_bytes(raw[:3], "big") >> 4
    return word * VBUS_LSB_V


def decode_current(raw: bytes, current_lsb_a: float) -> float:
    if len(raw) < 3:
        raise ValueError("INA228 CURRENT register is 3 bytes")
    word = int.from_bytes(raw[:3], "big") >> 4
    if word & 0x80000:
        word -= 0x100000
    return word * current_lsb_a


class Ina228Monitor:
    def __init__(self, bus: I2CTransfer, address: int, shunt_ohm: float) -> None:
        self._bus = bus
        self._address = address
        self._lsb = 0.0005 if shunt_ohm <= 0 else 0.005 / shunt_ohm * 1.0e-4

    def read(self) -> tuple[float, float]:
        voltage = decode_vbus(self._bus.read(self._address, VBUS_REGISTER, 3))
        current = decode_current(
            self._bus.read(self._address, CURRENT_REGISTER, 3),
            self._lsb,
        )
        return voltage, current
