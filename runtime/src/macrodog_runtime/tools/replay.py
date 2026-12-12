# SPDX-License-Identifier: Apache-2.0

"""Replay a tick log and check the recorded observation against the contract."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from macrodog_contract import ObservationLayout, RobotParams

from macrodog_runtime.telemetry.schema import unpack_tick


def replay(path: Path, robot: RobotParams, layout: ObservationLayout) -> list[str]:
    from mcap.reader import make_reader

    problems: list[str] = []
    default = np.array(robot.default_position_rad, dtype=np.float32)
    joint = layout.term("joint_pos")
    with path.open("rb") as handle:
        reader = make_reader(handle)
        count = 0
        for _schema, _channel, message in reader.iter_messages():
            record = unpack_tick(message.data, layout.size, len(robot.joint_names))
            observation = np.asarray(record["observation"], dtype=np.float32)
            if observation.shape != (layout.size,) or not np.all(np.isfinite(observation)):
                problems.append(f"tick {count} observation is not finite")
            expected = np.asarray(record["position"], dtype=np.float32) - default
            if not np.allclose(observation[joint.slice], expected, atol=1.0e-4):
                problems.append(f"tick {count} joint_pos does not match the log")
            count += 1
    if count == 0:
        problems.append("log has no ticks")
    return problems
