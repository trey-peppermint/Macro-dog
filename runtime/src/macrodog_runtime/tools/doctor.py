# SPDX-License-Identifier: Apache-2.0

"""Pre-flight checks that do not enable actuators."""

from __future__ import annotations

from dataclasses import dataclass

from macrodog_runtime.app import ControlApp


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def run_doctor(app: ControlApp) -> list[Check]:
    robot = app.robot
    obs = app.observation_layout
    action = app.action_layout
    front = [item.can_id for item in robot.bindings if item.bus == "can0"]
    rear = [item.can_id for item in robot.bindings if item.bus == "can1"]
    outside = set(robot.policy.outside_policy)
    return [
        Check(
            "observation",
            obs.size == 71 and obs.version == 2 and obs.terms[0].name == "base_ang_vel",
            f"{obs.size} values at {obs.control_hz:g} Hz",
        ),
        Check(
            "action",
            action.size == 12 and action.joint_names == robot.joint_names,
            " ".join(action.joint_names[:3]),
        ),
        Check(
            "buses",
            front == [11, 12, 13, 21, 22, 23] and rear == [31, 32, 33, 41, 42, 43],
            f"can0 {front} can1 {rear}",
        ),
        Check(
            "motor-power",
            robot.pdb.motor_power_topology == "central_star" and robot.pdb.distributes == "motor_power",
            robot.pdb.motor_power_topology,
        ),
        Check(
            "compute",
            app.hardware.board == "jetson_orin_nano_super" and robot.compute_board == "jetson_orin_nano_super",
            app.hardware.board,
        ),
        Check(
            "imu",
            robot.imu_primary == "lsm6dsv16x" and robot.imu_cross_check == "bno085",
            f"{robot.imu_primary} + {robot.imu_cross_check}",
        ),
        Check(
            "camera",
            robot.camera_vendor == "orbbec"
            and robot.camera_location == "front_visor"
            and app.hardware.camera_mount == "front_visor"
            and "camera" in outside,
            "front visor, outside the policy",
        ),
        Check(
            "outside-policy",
            outside == set(robot.policy.outside_policy) and "jaw" in outside and "camera" in outside,
            ",".join(robot.policy.outside_policy),
        ),
        Check(
            "knee-ratio",
            robot.knee_ratio == 1.5 and robot.knee_drive == "remote_hip_axis",
            "applied in the joint map, not the action decoder",
        ),
        Check(
            "battery",
            robot.battery.warn_v == 42.0 and robot.battery.trip_v == 39.6,
            f"warn {robot.battery.warn_v} V, trip {robot.battery.trip_v} V",
        ),
    ]


def doctor_ok(checks: list[Check]) -> bool:
    return all(item.ok for item in checks)
