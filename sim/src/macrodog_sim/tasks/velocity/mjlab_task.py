# SPDX-License-Identifier: Apache-2.0

"""mjlab velocity tasks.

Observation order comes from ``observation_layout_for``. Position targets use
the same scale, clip, and joint limits as ``joint_position_targets``. The knee
ratio is not applied here. Gallop probability is 0. There is no recovery task.
"""

from __future__ import annotations

import math

import torch
from mjlab.actuator import DcMotorActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.mdp import bad_orientation, nan_detection, time_out
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains.config import ROUGH_TERRAINS_CFG

from macrodog_contract import GAIT_NAMES, load_robot, observation_layout_for

from macrodog_sim.actuators import load_actuators
from macrodog_sim.config import (
    ACTION_CLIP,
    DECIMATION,
    DEFAULT_NUM_ENVS,
    EPISODE_LENGTH_S,
    GAIT_HZ,
    GAIT_PROBABILITY,
    HEIGHT_OFFSET_RANGE,
    HIDDEN_DIMS,
    KP_KD_SCALE,
    MAX_ITERATIONS,
    MOTOR_STRENGTH_SCALE,
    NUM_MINI_BATCHES,
    NUM_STEPS_PER_ENV,
    PHYSICS_TIMESTEP_S,
    PITCH_CMD_RANGE,
    PUSH_ANG_RAD_S,
    PUSH_INTERVAL_S,
    PUSH_LIN_M_S,
    PUSH_LIN_ROUGH_M_S,
    ROUGH_NUM_ENVS,
    SIM_CONE,
    SIM_ITERATIONS,
    SIM_LS_ITERATIONS,
    TILT_LIMIT_RAD,
    VX_RANGE,
    VY_RANGE,
    YAW_RANGE,
)
from macrodog_sim.model.build_mjcf import spec_without_actuators
from macrodog_sim.model.kinematics import stand_height
from macrodog_sim.randomization import ranges_for
from macrodog_sim.rewards import (
    SIGMA_HEIGHT,
    SIGMA_LIN,
    SIGMA_PITCH,
    SIGMA_YAW,
    WEIGHTS,
)

_REGISTERED = False
TASK_FLAT = "MacroDog-Velocity-Flat"
TASK_ROUGH = "MacroDog-Velocity-Rough"


class GaitCommandCfg(CommandTermCfg):
    def build(self, env) -> GaitCommand:
        return GaitCommand(self, env)


class GaitCommand(CommandTerm):
    """11-wide command: velocity, pose, gait one-hot, clock. Gallop is never drawn."""

    def __init__(self, cfg: GaitCommandCfg, env):
        super().__init__(cfg, env)
        self.robot = load_robot()
        self._command = torch.zeros(self.num_envs, 11, device=self.device)
        self.gait_index = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.phase = torch.zeros(self.num_envs, device=self.device)
        self.metrics["speed"] = torch.zeros(self.num_envs, device=self.device)
        probabilities = [GAIT_PROBABILITY[name] for name in GAIT_NAMES]
        self._prob = torch.tensor(probabilities, device=self.device, dtype=torch.float32)
        self._hz = torch.tensor([GAIT_HZ[name] for name in GAIT_NAMES], device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def _update_metrics(self) -> None:
        self.metrics["speed"][:] = torch.linalg.norm(self._command[:, 0:2], dim=-1)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        count = len(env_ids)
        choice = torch.multinomial(self._prob, count, replacement=True)
        self.gait_index[env_ids] = choice
        self.phase[env_ids] = 0.0
        velocity = torch.zeros(count, 3, device=self.device)
        pose = torch.zeros(count, 2, device=self.device)
        moving = choice != GAIT_NAMES.index("stand")
        if int(moving.sum()) > 0:
            n = int(moving.sum())
            velocity[moving, 0] = torch.empty(n, device=self.device).uniform_(*VX_RANGE)
            velocity[moving, 1] = torch.empty(n, device=self.device).uniform_(*VY_RANGE)
            velocity[moving, 2] = torch.empty(n, device=self.device).uniform_(*YAW_RANGE)
            pose[moving, 0] = torch.empty(n, device=self.device).uniform_(*HEIGHT_OFFSET_RANGE)
            pose[moving, 1] = torch.empty(n, device=self.device).uniform_(*PITCH_CMD_RANGE)
        self._command[env_ids, 0:3] = velocity
        self._command[env_ids, 3:5] = pose
        self._write_gait(env_ids)

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        index = slice(None) if env_ids is None else env_ids
        hz = self._hz[self.gait_index[index]]
        self.phase[index] = (self.phase[index] + hz * PHYSICS_TIMESTEP_S * DECIMATION) % 1.0
        self._write_gait(index if env_ids is not None else torch.arange(self.num_envs, device=self.device))

    def _write_gait(self, env_ids: torch.Tensor) -> None:
        one_hot = torch.nn.functional.one_hot(self.gait_index[env_ids], len(GAIT_NAMES)).float()
        self._command[env_ids, 5:9] = one_hot
        stand = self.gait_index[env_ids] == GAIT_NAMES.index("stand")
        angle = 2.0 * math.pi * self.phase[env_ids]
        clock = torch.stack((torch.sin(angle), torch.cos(angle)), dim=-1)
        clock[stand] = 0.0
        self._command[env_ids, 9:11] = clock


def actor_observation(env) -> torch.Tensor:
    robot = env.scene["robot"]
    layout = observation_layout_for(load_robot())
    command = env.command_manager.get_command("gait")
    terms = {
        "base_ang_vel": robot.data.root_link_ang_vel_b,
        "projected_gravity": robot.data.projected_gravity_b,
        "velocity_cmd": command[:, 0:3],
        "pose_cmd": command[:, 3:5],
        "gait_cmd": command[:, 5:9],
        "gait_clock": command[:, 9:11],
        "last_action": env.action_manager.action,
    }
    # MJCF depth-first order is the head bus, then the 12 leg joints.
    # Head terms are relative to the parameter-file default. The per-env
    # default_joint_pos is the held target, so it is not the baseline.
    spec = load_robot()
    q = robot.data.joint_pos - robot.data.default_joint_pos
    qd = robot.data.joint_vel
    n_leg = len(spec.joint_names)
    n_head = len(spec.head_joint_names)
    if q.shape[-1] == n_leg + n_head:
        nominal = torch.tensor(
            [spec.head_joint_spec(name).default_rad for name in spec.head_joint_names],
            device=q.device,
            dtype=q.dtype,
        )
        terms["head_joint_pos"] = robot.data.joint_pos[..., :n_head] - nominal
        terms["head_joint_vel"] = qd[..., :n_head]
        terms["head_joint_target"] = robot.data.default_joint_pos[..., :n_head] - nominal
        q = robot.data.joint_pos[..., n_head:] - robot.data.default_joint_pos[..., n_head:]
        qd = qd[..., n_head:]
    terms["joint_pos"] = q
    terms["joint_vel"] = qd
    return torch.cat([terms[term.name] for term in layout.terms], dim=-1)


def critic_observation(env) -> torch.Tensor:
    robot = env.scene["robot"]
    actor = actor_observation(env)
    height = robot.data.root_link_pos_w[:, 2:3]
    privileged = torch.cat(
        (
            robot.data.root_link_lin_vel_b,
            height,
            robot.data.actuator_force,
        ),
        dim=-1,
    )
    return torch.cat((actor, privileged), dim=-1)


def _tracking(error: torch.Tensor, sigma: float) -> torch.Tensor:
    return torch.exp(-torch.sum(error * error, dim=-1) / (sigma * sigma))


def track_linear(env) -> torch.Tensor:
    robot = env.scene["robot"]
    command = env.command_manager.get_command("gait")
    return _tracking(robot.data.root_link_lin_vel_b[:, 0:2] - command[:, 0:2], SIGMA_LIN)


def track_yaw(env) -> torch.Tensor:
    robot = env.scene["robot"]
    command = env.command_manager.get_command("gait")
    error = robot.data.root_link_ang_vel_b[:, 2:3] - command[:, 2:3]
    return _tracking(error, SIGMA_YAW)


def track_pose(env) -> torch.Tensor:
    robot = env.scene["robot"]
    command = env.command_manager.get_command("gait")
    target_h = stand_height(load_robot()) + command[:, 0]
    height = torch.exp(-torch.square(robot.data.root_link_pos_w[:, 2] - target_h) / SIGMA_HEIGHT**2)
    gravity = robot.data.projected_gravity_b
    pitch = torch.atan2(-gravity[:, 0], -gravity[:, 2])
    pitch_score = torch.exp(-torch.square(pitch - command[:, 1]) / SIGMA_PITCH**2)
    return 0.5 * (height + pitch_score)


def tilt_penalty(env) -> torch.Tensor:
    gravity = env.scene["robot"].data.projected_gravity_b
    return 1.0 - (-gravity[:, 2])


def action_rate(env) -> torch.Tensor:
    action = env.action_manager.action
    previous = getattr(action_rate, "previous", None)
    if previous is None or previous.shape != action.shape:
        previous = torch.zeros_like(action)
    rate = torch.sum(torch.square(action - previous), dim=-1)
    action_rate.previous = action.detach().clone()
    return rate


def termination_penalty(env) -> torch.Tensor:
    gravity = env.scene["robot"].data.projected_gravity_b
    fallen = torch.acos(torch.clamp(-gravity[:, 2], -1.0, 1.0)).abs() > TILT_LIMIT_RAD
    return fallen.float()


def randomize_head_pose(env, env_ids) -> None:
    """Hold a new head, ear, and jaw pose each episode. Legs are untouched."""

    spec = load_robot()
    asset = env.scene["robot"]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    joint_ids, _ = asset.find_joints(list(spec.head_joint_names), preserve_order=True)
    lower = torch.tensor(
        [spec.head_joint_spec(name).lower_rad for name in spec.head_joint_names],
        device=env.device,
    )
    upper = torch.tensor(
        [spec.head_joint_spec(name).upper_rad for name in spec.head_joint_names],
        device=env.device,
    )
    sample = lower + (upper - lower) * torch.rand((len(env_ids), len(joint_ids)), device=env.device)
    asset.data.default_joint_pos[env_ids[:, None], joint_ids] = sample


def randomize_bus_voltage(env, env_ids, voltage_range: tuple[float, float], nominal: float) -> None:
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    scale = torch.empty(len(env_ids), device=env.device).uniform_(*voltage_range) / nominal
    for actuator in env.scene["robot"].actuators:
        limit = getattr(actuator, "velocity_limit_motor", None)
        if limit is None:
            continue
        limit[env_ids] = float(actuator.cfg.velocity_limit) * scale.unsqueeze(-1)


def _robot_cfg() -> EntityCfg:
    robot = load_robot()
    actuators = load_actuators()
    groups = []
    for suffix in robot.joint_suffixes:
        spec = robot.joint_spec(suffix)
        groups.append(
            DcMotorActuatorCfg(
                target_names_expr=(f".*_{suffix}",),
                stiffness=actuators.kp[suffix],
                damping=actuators.kd[suffix],
                effort_limit=spec.peak_nm,
                saturation_effort=spec.peak_nm,
                velocity_limit=spec.no_load_rad_s,
                armature=actuators.armature(suffix, robot.knee_ratio),
                frictionloss=actuators.frictionloss_nm[suffix],
                viscous_damping=actuators.damping[suffix],
                delay_min_lag=2,
                delay_max_lag=6,
            )
        )
    for name in robot.head_joint_names:
        spec = robot.head_joint_spec(name)
        groups.append(
            DcMotorActuatorCfg(
                target_names_expr=(name,),
                stiffness=actuators.kp[name],
                damping=actuators.kd[name],
                effort_limit=spec.peak_nm,
                saturation_effort=spec.peak_nm,
                velocity_limit=spec.no_load_rad_s,
                armature=actuators.rotor_inertia_kg_m2,
                frictionloss=actuators.frictionloss_nm[name],
                viscous_damping=actuators.damping[name],
                delay_min_lag=0,
                delay_max_lag=0,
            )
        )
    return EntityCfg(
        spec_fn=spec_without_actuators,
        articulation=EntityArticulationInfoCfg(
            actuators=tuple(groups),
            soft_joint_pos_limit_factor=1.0,
        ),
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, stand_height(robot)),
            joint_pos={
                **{
                    name: float(value)
                    for name, value in zip(
                        robot.joint_names, robot.default_position_rad, strict=True
                    )
                },
                **{
                    name: robot.head_joint_spec(name).default_rad
                    for name in robot.head_joint_names
                },
            },
        ),
        sort_actuators=True,
    )


def _action_cfg() -> JointPositionActionCfg:
    robot = load_robot()
    clip = {}
    for suffix in robot.joint_suffixes:
        spec = robot.joint_spec(suffix)
        clip[f".*_{suffix}"] = (spec.lower_rad, spec.upper_rad)
    return JointPositionActionCfg(
        entity_name="robot",
        actuator_names=tuple(robot.joint_names),
        scale=robot.policy.action_scale_rad,
        use_default_offset=True,
        preserve_order=True,
        clip=clip,
    )


def make_env(rough: bool = False, play: bool = False) -> ManagerBasedRlEnvCfg:
    robot = load_robot()
    ranges = ranges_for(robot, rough=rough)
    cfg = make_velocity_env_cfg()
    cfg.scene.entities = {"robot": _robot_cfg()}
    cfg.scene.num_envs = 1 if play else (ROUGH_NUM_ENVS if rough else DEFAULT_NUM_ENVS)
    cfg.scene.extent = 2.0
    foot_names = tuple(f"{leg}_foot" for leg in robot.leg_order)
    feet = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(mode="geom", pattern=foot_names, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
        history_length=4,
    )
    trunk = ContactSensorCfg(
        name="trunk_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=("hip_front_geom", "head_geom"),
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        history_length=4,
    )
    cfg.scene.sensors = (feet, trunk)
    if rough:
        cfg.scene.terrain.terrain_type = "generator"
        cfg.scene.terrain.terrain_generator = ROUGH_TERRAINS_CFG
    else:
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None
        cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.observations = {
        "actor": ObservationGroupCfg(
            terms={"policy": ObservationTermCfg(func=actor_observation, delay_max_lag=0 if play else 1)},
            enable_corruption=not play,
        ),
        "critic": ObservationGroupCfg(
            terms={"policy": ObservationTermCfg(func=critic_observation)},
            enable_corruption=False,
        ),
    }
    cfg.actions = {"joint_pos": _action_cfg()}
    cfg.commands = {
        "gait": GaitCommandCfg(resampling_time_range=(5.0, 10.0)),
    }
    cfg.rewards = {
        "linear_velocity": RewardTermCfg(func=track_linear, weight=WEIGHTS["linear_velocity"]),
        "yaw_rate": RewardTermCfg(func=track_yaw, weight=WEIGHTS["yaw_rate"]),
        "pose": RewardTermCfg(func=track_pose, weight=WEIGHTS["pose"]),
        "tilt": RewardTermCfg(func=tilt_penalty, weight=WEIGHTS["tilt"]),
        "action_rate": RewardTermCfg(func=action_rate, weight=WEIGHTS["action_rate"]),
        "termination": RewardTermCfg(func=termination_penalty, weight=WEIGHTS["termination"]),
    }
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=time_out, time_out=True),
        "fell_over": TerminationTermCfg(
            func=bad_orientation,
            params={"limit_angle": TILT_LIMIT_RAD},
        ),
        "nan": TerminationTermCfg(func=nan_detection),
    }
    cfg.curriculum = {}
    cfg.metrics = {}
    push = PUSH_LIN_ROUGH_M_S if rough else PUSH_LIN_M_S
    cfg.events = {
        "reset_base": EventTermCfg(
            func=envs_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {
                    "x": (-0.1, 0.1),
                    "y": (-0.1, 0.1),
                    "z": (0.0, 0.0),
                    "yaw": (-math.pi, math.pi),
                },
                "velocity_range": {
                    "x": (-ranges.init_base_vel, ranges.init_base_vel),
                    "y": (-ranges.init_base_vel, ranges.init_base_vel),
                    "z": (-ranges.init_base_vel, ranges.init_base_vel),
                    "roll": (-ranges.init_base_vel, ranges.init_base_vel),
                    "pitch": (-ranges.init_base_vel, ranges.init_base_vel),
                    "yaw": (-ranges.init_base_vel, ranges.init_base_vel),
                },
            },
        ),
        "reset_robot_joints": EventTermCfg(
            func=envs_mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-ranges.init_joint_rad, ranges.init_joint_rad),
                "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),
        "push_robot": EventTermCfg(
            func=envs_mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=PUSH_INTERVAL_S,
            params={
                "velocity_range": {
                    "x": (-push, push),
                    "y": (-push, push),
                    "z": (-0.2, 0.2),
                    "roll": (-PUSH_ANG_RAD_S, PUSH_ANG_RAD_S),
                    "pitch": (-PUSH_ANG_RAD_S, PUSH_ANG_RAD_S),
                    "yaw": (-PUSH_ANG_RAD_S, PUSH_ANG_RAD_S),
                },
            },
        ),
        "foot_friction": EventTermCfg(
            mode="startup",
            func=dr.geom_friction,
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=foot_names),
                "operation": "abs",
                "ranges": ranges.foot_friction,
                "shared_random": True,
            },
        ),
        "encoder_bias": EventTermCfg(
            mode="startup",
            func=dr.encoder_bias,
            params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": ranges.encoder_bias_rad},
        ),
        "trunk_inertia": EventTermCfg(
            mode="startup",
            func=dr.pseudo_inertia,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("hip_front",)),
                "alpha_range": ranges.trunk_mass_alpha,
            },
        ),
        "link_inertia": EventTermCfg(
            mode="startup",
            func=dr.pseudo_inertia,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=(".*_hip", ".*_thigh", ".*_shank"),
                ),
                "alpha_range": ranges.link_mass_alpha,
            },
        ),
        "payload": EventTermCfg(
            mode="startup",
            func=dr.body_mass,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("hip_front",)),
                "ranges": ranges.payload_kg,
                "operation": "add",
            },
        ),
        "trunk_com": EventTermCfg(
            mode="startup",
            func=dr.body_com_offset,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("hip_front",)),
                "operation": "add",
                "ranges": {0: ranges.trunk_com_m, 1: ranges.trunk_com_m, 2: ranges.trunk_com_m},
            },
        ),
        "pd_gains": EventTermCfg(
            mode="startup",
            func=dr.pd_gains,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "kp_range": KP_KD_SCALE,
                "kd_range": KP_KD_SCALE,
                "operation": "scale",
            },
        ),
        "effort": EventTermCfg(
            mode="startup",
            func=dr.effort_limits,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "effort_limit_range": MOTOR_STRENGTH_SCALE,
                "operation": "scale",
            },
        ),
        "joint_friction": EventTermCfg(
            mode="startup",
            func=dr.joint_friction,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
                "ranges": ranges.joint_friction_damping_scale,
                "operation": "scale",
            },
        ),
        "joint_damping": EventTermCfg(
            mode="startup",
            func=dr.joint_damping,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
                "ranges": ranges.joint_friction_damping_scale,
                "operation": "scale",
            },
        ),
        "armature": EventTermCfg(
            mode="startup",
            func=dr.joint_armature,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
                "ranges": ranges.armature_scale,
                "operation": "scale",
            },
        ),
        "jaw_payload": EventTermCfg(
            mode="startup",
            func=dr.body_mass,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("jaw",)),
                "ranges": (0.0, 0.25),
                "operation": "add",
            },
        ),
        "head_pose": EventTermCfg(
            mode="reset",
            func=randomize_head_pose,
            params={},
        ),
        "bus_voltage": EventTermCfg(
            mode="startup",
            func=randomize_bus_voltage,
            params={
                "voltage_range": ranges.voltage_v,
                "nominal": robot.battery.nominal_v,
            },
        ),
    }
    if play:
        cfg.events.pop("push_robot", None)
    cfg.sim.mujoco.timestep = PHYSICS_TIMESTEP_S
    cfg.sim.mujoco.iterations = SIM_ITERATIONS
    cfg.sim.mujoco.ls_iterations = SIM_LS_ITERATIONS
    cfg.sim.mujoco.cone = SIM_CONE
    cfg.decimation = DECIMATION
    cfg.episode_length_s = EPISODE_LENGTH_S
    cfg.viewer.body_name = robot.root_link
    cfg.viewer.entity_name = "robot"
    return cfg


def runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=HIDDEN_DIMS,
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=HIDDEN_DIMS,
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.01,
            num_learning_epochs=5,
            num_mini_batches=NUM_MINI_BATCHES,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name="macrodog_velocity",
        save_interval=50,
        num_steps_per_env=NUM_STEPS_PER_ENV,
        max_iterations=MAX_ITERATIONS,
        logger="tensorboard",
        clip_actions=ACTION_CLIP,
    )


def register() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    rl = runner_cfg()
    register_mjlab_task(
        task_id=TASK_FLAT,
        env_cfg=make_env(rough=False),
        play_env_cfg=make_env(rough=False, play=True),
        rl_cfg=rl,
        runner_cls=VelocityOnPolicyRunner,
    )
    register_mjlab_task(
        task_id=TASK_ROUGH,
        env_cfg=make_env(rough=True),
        play_env_cfg=make_env(rough=True, play=True),
        rl_cfg=rl,
        runner_cls=VelocityOnPolicyRunner,
    )
    _REGISTERED = True
