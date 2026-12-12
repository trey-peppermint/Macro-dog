# SPDX-License-Identifier: Apache-2.0

"""Training and physics constants that are not in ``params/robot.toml``.

Joint ranges, the action scale, and the control rate stay in the parameter
file. These values are the sim copy of the scene solver settings and the
16 GB training defaults.
"""

from __future__ import annotations

PHYSICS_TIMESTEP_S = 0.005
DECIMATION = 4
SIM_ITERATIONS = 10
SIM_LS_ITERATIONS = 20
SIM_INTEGRATOR = "implicitfast"
SIM_CONE = "elliptic"
GRAVITY = (0.0, 0.0, -9.81)

# Policy rate is robot.policy.control_hz (50). 0.005 * 4 = 0.02 s.
CONTROL_PERIOD_S = PHYSICS_TIMESTEP_S * DECIMATION

ACTION_CLIP = 1.0
EPISODE_LENGTH_S = 20.0
TILT_LIMIT_RAD = 70.0 * 3.141592653589793 / 180.0

# RTX 5080 16 GB. 4096 environments is the 24 GB figure and is not the default.
DEFAULT_NUM_ENVS = 2048
ROUGH_NUM_ENVS = 1024
NUM_STEPS_PER_ENV = 24
NUM_MINI_BATCHES = 4
HIDDEN_DIMS = (512, 256, 128)
MAX_ITERATIONS = 10_000

SMOKE_NUM_ENVS = 16
SMOKE_ITERATIONS = 5
SMOKE_STEPS_PER_ENV = 8
SMOKE_HIDDEN_DIMS = (64, 64)

# Command ranges from the training plan. Gallop is stored and not sampled.
VX_RANGE = (-0.5, 1.0)
VY_RANGE = (-0.4, 0.4)
YAW_RANGE = (-1.5, 1.5)
HEIGHT_OFFSET_RANGE = (-0.05, 0.05)
PITCH_CMD_RANGE = (-0.2, 0.2)
GAIT_HZ = {"stand": 0.0, "walk": 1.5, "trot": 2.5, "gallop": 3.5}
# 10% zero (stand) commands. The remaining mass is walk and trot. Gallop is 0.
GAIT_PROBABILITY = {"stand": 0.10, "walk": 0.45, "trot": 0.45, "gallop": 0.0}
RESAMPLE_S = (5.0, 10.0)

# Domain randomization. Mass scales are converted to pseudo-inertia alpha
# (mass scales by e^{2α}) where the mjlab event needs that form.
TRUNK_MASS_SCALE = (0.85, 1.15)
LINK_MASS_SCALE = (0.90, 1.10)
PAYLOAD_FRACTION = (0.0, 0.10)
TRUNK_COM_FRACTION_OF_LENGTH = 0.05
FOOT_FRICTION_RANGE = (0.4, 1.2)
MOTOR_STRENGTH_SCALE = (0.8, 1.1)
KP_KD_SCALE = (0.8, 1.2)
JOINT_FRICTION_DAMPING_SCALE = (0.5, 1.5)
ARMATURE_SCALE = (0.7, 1.3)
ACTION_DELAY_S = (0.01, 0.03)
OBS_DELAY_S = (0.0, 0.01)
ENCODER_BIAS_RAD = (-0.03, 0.03)
GYRO_NOISE_RAD_S = 0.2
GYRO_BIAS_RAD_S = 0.02
GRAVITY_NOISE = 0.05
JOINT_POS_NOISE_RAD = 0.01
JOINT_VEL_NOISE_RAD_S = 1.5
PUSH_LIN_M_S = 0.5
PUSH_LIN_ROUGH_M_S = 1.0
PUSH_ANG_RAD_S = 0.5
PUSH_INTERVAL_S = (5.0, 10.0)
INIT_JOINT_RAD = 0.1
INIT_BASE_VEL_M_S = 0.3
