# SPDX-License-Identifier: Apache-2.0

"""Frame codecs, IMU math, teleop, and the devices that stay outside the policy."""

from __future__ import annotations

import math

import numpy as np
import pytest

from macrodog_runtime.hal.buses.robstride import (
    COMMAND_TYPES,
    decode_feedback,
    encode_motion,
    encode_stop,
    feedback_can_id,
    pack_frame,
    unpack_frame,
)
from macrodog_runtime.hal.buses.socketcan import SocketCANPort
from macrodog_runtime.hal.imus.bno085 import (
    parse_game_rotation,
    parse_shtp,
    shtp_packet,
)
from macrodog_runtime.hal.imus.fusion import (
    gravity_from_specific_force,
    gravity_from_tilt,
    quat_angle,
    rotate,
    tilt_angles,
)
from macrodog_runtime.hal.imus.lsm6dsv16x import WHO_AM_I, WHO_AM_I_VALUE, Lsm6dsv16x
from macrodog_runtime.hal.power import decode_current, decode_vbus
from macrodog_runtime.peripherals.base import BodyStub
from macrodog_runtime.peripherals.camera import DepthFrame, OrbbecVisorCapture
from macrodog_runtime.teleop.gamepad import BTN_NORTH, BTN_TR, command_from_axes
from macrodog_runtime.teleop.keyboard import command_from_key
from macrodog_runtime.teleop.messages import (
    OperatorCommand,
    pack_command,
    unpack_command,
)


def test_motion_frame_matches_the_zero_command_literal() -> None:
    can_id, data = encode_motion(11, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert can_id == 0x0180000B
    assert data == bytes.fromhex("8000800000000000")
    decoded = decode_feedback(feedback_can_id(11, 0), bytes.fromhex("80008000800000fa"))
    assert decoded is not None
    assert decoded["motor_id"] == 11
    assert decoded["position_rad"] == pytest.approx(0.0, abs=1e-3)
    assert decoded["temperature_c"] == pytest.approx(25.0)
    assert COMMAND_TYPES == (1, 2, 3, 4, 6)
    stop_id, stop_data = encode_stop(11)
    assert stop_id == 0x0400000B
    assert set(stop_data) == {0}


def test_socketcan_port_uses_extended_frames() -> None:
    class Fake:
        def __init__(self, interface: str) -> None:
            self.interface = interface
            self.sent: list[bytes] = []
            self.inbox: list[bytes] = []

        def send(self, data: bytes) -> None:
            self.sent.append(data)

        def recv(self, size: int) -> bytes:
            if not self.inbox:
                raise BlockingIOError
            return self.inbox.pop(0)

        def close(self) -> None:
            return None

    fake = Fake("can0")
    port = SocketCANPort("can0", factory=lambda _name: fake)
    port.send(0x0180000B, bytes.fromhex("8000800000000000"))
    can_id, payload = unpack_frame(fake.sent[0])
    assert can_id == 0x0180000B
    assert payload == bytes.fromhex("8000800000000000")
    fake.inbox.append(
        pack_frame(feedback_can_id(11), bytes.fromhex("80008000800000fa"))
    )
    frames = port.drain()
    assert frames[0][0] == feedback_can_id(11)


def test_spi_transfer_matches_the_kernel_layout() -> None:
    import array

    from macrodog_runtime.hal.imus.lsm6dsv16x import struct_transfer

    tx = array.array("B", [0x8F, 0x00])
    rx = array.array("B", [0x00, 0x00])
    blob = struct_transfer(tx, rx)
    assert len(blob) == 32
    assert int.from_bytes(blob[16:20], "little") == 2
    assert blob[26] == 8


def test_lsm6_scales_a_rest_reading_to_downward_gravity() -> None:
    class FakeSpi:
        def __init__(self) -> None:
            self.regs = {WHO_AM_I: WHO_AM_I_VALUE}

        def transfer(self, tx: bytes) -> bytes:
            register = tx[0] & 0x7F
            if tx[0] & 0x80:
                if register == WHO_AM_I:
                    return bytes((tx[0], self.regs[WHO_AM_I]))
                # 1 g upward on z, gyro still. Counts are little-endian int16.
                raw = bytearray(len(tx))
                if register == 0x28 and len(tx) >= 7:
                    counts = int(round(9.80665 / (4.0 * 9.80665 / 32768.0)))
                    raw[5] = counts & 0xFF
                    raw[6] = (counts >> 8) & 0xFF
                return bytes(raw)
            self.regs[register] = tx[1]
            return bytes(tx)

    imu = Lsm6dsv16x(FakeSpi(), (1.0, 0.0, 0.0, 0.0))
    imu.configure()
    sample = imu.sample(0.0, 0.02)
    assert sample.healthy
    assert sample.projected_gravity[2] == pytest.approx(-1.0, abs=1e-3)
    assert abs(float(sample.projected_gravity[0])) < 1e-3


def test_imu_tilt_and_bno_crosscheck() -> None:
    gravity = gravity_from_tilt(math.radians(60), 0.0)
    roll, pitch = tilt_angles(gravity)
    assert roll == pytest.approx(math.radians(60), abs=1e-6)
    assert pitch == pytest.approx(0.0, abs=1e-6)
    assert gravity_from_specific_force(np.array([0.0, 0.0, 9.81]))[2] == pytest.approx(
        -1.0
    )
    yaw = np.array([0.0, 0.0, 1.0])
    turned = rotate(np.array([0.0, 0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
    assert turned[0] == pytest.approx(-1.0, abs=1e-6)
    del yaw
    payload = bytearray(14)
    payload[0] = 0x08
    payload[10] = 0x00
    payload[11] = 0x40  # real = 16384
    quat = parse_game_rotation(bytes(payload))
    assert quat[0] == pytest.approx(1.0, abs=1e-4)
    packet = shtp_packet(3, bytes(payload))
    channel, body = parse_shtp(packet)
    assert channel == 3
    assert quat_angle(quat, np.array([0.0, 0.0, 0.0, 1.0])) == pytest.approx(
        math.pi, abs=1e-3
    )


def test_pdb_decoder_is_one_pack_reading() -> None:
    # 48 V / 195.3125 µV, shifted into the INA228 24-bit alignment.
    counts = int(round(48.0 / 195.3125e-6))
    raw = (counts << 4).to_bytes(3, "big")
    assert decode_vbus(raw) == pytest.approx(48.0, rel=1e-4)
    assert decode_current((0).to_bytes(3, "big"), 0.001) == 0.0


def test_gamepad_keyboard_and_datagram() -> None:
    command = command_from_axes(
        left_x=0.0, left_y=-1.0, right_x=0.5, buttons={BTN_NORTH, BTN_TR}
    )
    assert command.vx == pytest.approx(1.0)
    assert command.yaw == pytest.approx(0.5)
    assert command.request_walk is True
    assert command.estop is True
    typed = command_from_key("e", OperatorCommand())
    assert typed.estop is True
    blob = pack_command(command, 10)
    restored = unpack_command(blob, 0.2)
    assert restored.request_walk is True
    assert restored.estop is True
    assert restored.vx == pytest.approx(command.vx)


def test_visor_head_ears_and_tail_stay_out_of_the_policy() -> None:
    seen: list[DepthFrame] = []

    def opener() -> DepthFrame:
        frame = DepthFrame(0.0, 640, 480, "depth_mm", "front_visor", b"")
        seen.append(frame)
        return frame

    camera = OrbbecVisorCapture(opener)
    assert camera.affects_locomotion is False
    assert camera.capture() is None
    camera.start()
    assert camera.capture() is not None
    assert seen[0].mount == "front_visor"
    for name in ("head", "ear_fins", "tail"):
        device = BodyStub(name)
        assert device.affects_locomotion is False
        assert device.joint_names == ()
