# SPDX-License-Identifier: Apache-2.0

"""Velocity, pose, and gait commands. Gallop is in the one-hot and is not sampled."""

from __future__ import annotations

import math

import numpy as np
from macrodog_contract import GAIT_NAMES

from macrodog_sim.config import (
    GAIT_HZ,
    GAIT_PROBABILITY,
    HEIGHT_OFFSET_RANGE,
    PITCH_CMD_RANGE,
    RESAMPLE_S,
    VX_RANGE,
    VY_RANGE,
    YAW_RANGE,
)


def desired_stance(gait: str, phase: float) -> np.ndarray:
    """Foot order is fl, fr, rl, rr. True means the schedule wants stance."""

    if gait == "stand":
        return np.ones(4, dtype=bool)
    if gait == "trot":
        lead = (phase % 1.0) < 0.5
        return np.array([lead, not lead, not lead, lead])
    if gait == "walk":
        offsets = np.array([0.0, 0.5, 0.75, 0.25])
        local = (phase - offsets) % 1.0
        return local < 0.75
    # Gallop is stored so the clock metadata is complete. It is not sampled.
    offsets = np.array([0.0, 0.1, 0.5, 0.6])
    local = (phase - offsets) % 1.0
    return local < 0.4


class GaitCommand:
    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.velocity = np.zeros(3)
        self.pose = np.zeros(2)
        self.gait = "stand"
        self.phase = 0.0
        self.time_left = 0.0
        self.resample()

    def resample(self) -> str:
        names = list(GAIT_NAMES)
        probabilities = np.array([GAIT_PROBABILITY[name] for name in names], dtype=float)
        if probabilities.sum() <= 0.0 or GAIT_PROBABILITY["gallop"] != 0.0:
            raise ValueError("gallop must stay at probability 0 and the others must sum to 1")
        probabilities = probabilities / probabilities.sum()
        self.gait = str(self.rng.choice(names, p=probabilities))
        if self.gait == "stand":
            self.velocity[:] = 0.0
            self.pose[:] = 0.0
            self.phase = 0.0
        else:
            self.velocity[0] = self.rng.uniform(*VX_RANGE)
            self.velocity[1] = self.rng.uniform(*VY_RANGE)
            self.velocity[2] = self.rng.uniform(*YAW_RANGE)
            self.pose[0] = self.rng.uniform(*HEIGHT_OFFSET_RANGE)
            self.pose[1] = self.rng.uniform(*PITCH_CMD_RANGE)
        self.time_left = float(self.rng.uniform(*RESAMPLE_S))
        return self.gait

    def advance(self, dt: float) -> None:
        self.phase = (self.phase + GAIT_HZ[self.gait] * dt) % 1.0
        self.time_left -= dt
        if self.time_left <= 0.0:
            self.resample()

    @property
    def zero_command(self) -> bool:
        return self.gait == "stand"

    @property
    def one_hot(self) -> np.ndarray:
        vector = np.zeros(len(GAIT_NAMES))
        vector[GAIT_NAMES.index(self.gait)] = 1.0
        return vector

    @property
    def clock(self) -> np.ndarray:
        if self.gait == "stand":
            return np.zeros(2)
        angle = 2.0 * math.pi * self.phase
        return np.array([math.sin(angle), math.cos(angle)])

    def as_vector(self) -> np.ndarray:
        return np.concatenate([self.velocity, self.pose, self.one_hot, self.clock])
