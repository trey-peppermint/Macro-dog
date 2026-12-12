# SPDX-License-Identifier: Apache-2.0

"""LSM6DSV16X over SPI. Registers follow the public datasheet map.

The driver reads raw gyro and accelerometer and runs the in-house
complementary filter. ST's closed-source fusion library is not used.
"""

from __future__ import annotations

import array
import math
from collections.abc import Callable

import numpy as np

from macrodog_runtime.hal.imus.fusion import (
    ComplementaryFilter,
    gravity_from_specific_force,
    rotate,
)
from macrodog_runtime.hal.types import ImuSample

WHO_AM_I = 0x0F
WHO_AM_I_VALUE = 0x70
CTRL1 = 0x10
CTRL2 = 0x11
CTRL3 = 0x12
CTRL6 = 0x15
CTRL8 = 0x17
OUTX_L_G = 0x22
OUTX_L_A = 0x28

CTRL3_RESET = 0x01
CTRL3_BDU_IF_INC = 0x44
ODR_240_HZ = 0x07
CTRL6_FS_2000_DPS = 0x04
CTRL8_FS_4G = 0x01

GYRO_RAD_PER_LSB = (2000.0 / 32768.0) * (math.pi / 180.0)
ACCEL_M_S2_PER_LSB = (4.0 * 9.80665) / 32768.0

SPI_IOC_WR_MODE = 0x40016B01
SPI_IOC_WR_MAX_SPEED_HZ = 0x40046B04
SPI_IOC_MESSAGE_1 = 0x40206B00


class SpiTransfer:
    def transfer(self, tx: bytes) -> bytes: ...


class Lsm6dsv16x:
    def __init__(
        self,
        spi: SpiTransfer,
        mount_quat_wxyz: tuple[float, float, float, float],
    ) -> None:
        self._spi = spi
        self._mount = np.array(mount_quat_wxyz, dtype=float)
        self._filter = ComplementaryFilter()
        self._configured = False

    def configure(self) -> None:
        who = self.read_u8(WHO_AM_I)
        if who != WHO_AM_I_VALUE:
            raise OSError(f"LSM6DSV16X WHO_AM_I was 0x{who:02x}, expected 0x70")
        self.write_u8(CTRL3, CTRL3_RESET)
        self.write_u8(CTRL3, CTRL3_BDU_IF_INC)
        self.write_u8(CTRL1, ODR_240_HZ)
        self.write_u8(CTRL2, ODR_240_HZ)
        self.write_u8(CTRL6, CTRL6_FS_2000_DPS)
        self.write_u8(CTRL8, CTRL8_FS_4G)
        self._configured = True

    def read_u8(self, register: int) -> int:
        rx = self._spi.transfer(bytes((register | 0x80, 0x00)))
        return rx[1]

    def write_u8(self, register: int, value: int) -> None:
        self._spi.transfer(bytes((register & 0x7F, value & 0xFF)))

    def read_raw(self) -> tuple[np.ndarray, np.ndarray]:
        gyro = self._read_i16s(OUTX_L_G, 3) * GYRO_RAD_PER_LSB
        accel = self._read_i16s(OUTX_L_A, 3) * ACCEL_M_S2_PER_LSB
        return gyro, accel

    def sample(self, now_s: float, dt_s: float) -> ImuSample:
        if not self._configured:
            self.configure()
        gyro_s, accel_s = self.read_raw()
        gyro = rotate(self._mount, gyro_s)
        accel = rotate(self._mount, accel_s)
        quat = self._filter.update(gyro, accel, dt_s)
        gravity = rotate(self._mount, gravity_from_specific_force(accel_s))
        return ImuSample(quat, gyro, gravity, now_s, True, None)

    def _read_i16s(self, register: int, count: int) -> np.ndarray:
        length = count * 2
        rx = self._spi.transfer(bytes((register | 0x80,)) + bytes(length))
        values = np.frombuffer(rx[1:], dtype="<i2")
        return values.astype(float)


def open_spidev(path: str, hz: int) -> SpiTransfer:
    """Open ``/dev/spidev*`` with the Linux SPI ioctls. No spidev package."""

    import fcntl
    import os

    fd = os.open(path, os.O_RDWR)
    mode = array.array("B", [0])
    fcntl.ioctl(fd, SPI_IOC_WR_MODE, mode)
    speed = array.array("I", [hz])
    fcntl.ioctl(fd, SPI_IOC_WR_MAX_SPEED_HZ, speed)

    class _FdSpi:
        def transfer(self, tx: bytes) -> bytes:
            rx = bytearray(len(tx))
            tx_buf = array.array("B", tx)
            rx_buf = array.array("B", rx)
            item = struct_transfer(tx_buf, rx_buf)
            fcntl.ioctl(fd, SPI_IOC_MESSAGE_1, item)
            return bytes(rx_buf)

        def close(self) -> None:
            os.close(fd)

    return _FdSpi()


def struct_transfer(tx: array.array, rx: array.array) -> bytearray:
    import ctypes

    class _Transfer(ctypes.Structure):
        _pack_ = 1
        _fields_ = [
            ("tx_buf", ctypes.c_uint64),
            ("rx_buf", ctypes.c_uint64),
            ("length", ctypes.c_uint32),
            ("speed_hz", ctypes.c_uint32),
            ("delay_usecs", ctypes.c_uint16),
            ("bits_per_word", ctypes.c_uint8),
            ("cs_change", ctypes.c_uint8),
            ("tx_nbits", ctypes.c_uint8),
            ("rx_nbits", ctypes.c_uint8),
            ("word_delay_usecs", ctypes.c_uint8),
            ("pad", ctypes.c_uint8),
        ]

    message = _Transfer()
    message.tx_buf = ctypes.addressof(ctypes.c_char.from_buffer(tx))
    message.rx_buf = ctypes.addressof(ctypes.c_char.from_buffer(rx))
    message.length = len(tx)
    message.bits_per_word = 8
    if ctypes.sizeof(message) != 32:
        raise RuntimeError("spi_ioc_transfer must be 32 bytes")
    return bytearray(message)  # type: ignore[arg-type]
