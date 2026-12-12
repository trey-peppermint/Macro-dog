# SPDX-License-Identifier: Apache-2.0

"""Shared robot parameters and the observation and action contract.

Sim and runtime import this package. They do not retype joint order or the
observation layout.
"""

from macrodog_contract.errors import ContractError
from macrodog_contract.layout import (
    GAIT_NAMES,
    LAYOUT_VERSION,
    ActionLayout,
    LayoutTerm,
    ObservationLayout,
    action_layout,
    assemble_observation,
    joint_position_targets,
    observation_layout,
)
from macrodog_contract.params import (
    PARAMS_PATH,
    BatterySpec,
    JointBinding,
    JointSpec,
    RobotParams,
    default_params_path,
    load_robot,
)

__all__ = [
    "GAIT_NAMES",
    "LAYOUT_VERSION",
    "PARAMS_PATH",
    "ActionLayout",
    "BatterySpec",
    "ContractError",
    "JointBinding",
    "JointSpec",
    "LayoutTerm",
    "ObservationLayout",
    "RobotParams",
    "action_layout",
    "action_layout_for",
    "assemble_observation",
    "default_params_path",
    "joint_position_targets",
    "load_robot",
    "observation_layout",
    "observation_layout_for",
]


def observation_layout_for(robot: RobotParams) -> ObservationLayout:
    """Observation layout for a loaded robot.

    Leg blocks follow ``robot.joint_names``. Head blocks follow
    ``robot.head_joint_names`` and are not action outputs.
    """

    return observation_layout(
        robot.joint_names,
        control_hz=robot.policy.control_hz,
        head_joint_names=robot.head_joint_names,
    )


def action_layout_for(robot: RobotParams) -> ActionLayout:
    """Action layout for a loaded robot, in ``robot.joint_names`` order."""

    return action_layout(robot.joint_names, scale_rad=robot.policy.action_scale_rad)
