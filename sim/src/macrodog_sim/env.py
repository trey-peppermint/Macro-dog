# SPDX-License-Identifier: Apache-2.0

"""CPU MuJoCo environment. Training on a GPU uses the mjlab task instead."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
from macrodog_contract import (
    action_layout_for,
    joint_position_targets,
    load_robot,
    observation_layout_for,
)

from macrodog_sim.commands import GaitCommand, desired_stance
from macrodog_sim.config import (
    ACTION_CLIP,
    CONTROL_PERIOD_S,
    DECIMATION,
    EPISODE_LENGTH_S,
    TILT_LIMIT_RAD,
)
from macrodog_sim.model.collision import WELDED
from macrodog_sim.model.kinematics import stand_height
from macrodog_sim.model.loader import load_model
from macrodog_sim.observe import flat_observation
from macrodog_sim.paths import SCENE_XML
from macrodog_sim.physics import DelayBuffer, impedance_torque
from macrodog_sim.randomization import sample_draw
from macrodog_sim.rewards import RewardInputs, fallen, total_reward


class CpuEnv:
    def __init__(
        self,
        num_envs: int = 1,
        *,
        seed: int = 0,
        randomize: bool = False,
        scene: Path | None = None,
    ):
        self.robot = load_robot()
        _, self.description = load_model(robot=self.robot)
        self.layout = observation_layout_for(self.robot)
        self.actions = action_layout_for(self.robot)
        self.scene_path = scene or SCENE_XML
        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.num_envs = num_envs
        self.randomize = randomize
        self.rng = np.random.default_rng(seed)
        self.data = [mujoco.MjData(self.model) for _ in range(num_envs)]
        self.commands = [GaitCommand(self.rng) for _ in range(num_envs)]
        self.stand_height = stand_height(self.robot)
        self._index_model()
        self.last_action = np.zeros((num_envs, self.actions.size))
        self.air_time = np.zeros((num_envs, 4))
        self.previous_qd = np.zeros((num_envs, self.actions.size))
        self.step_count = np.zeros(num_envs, dtype=int)
        self.delay = [
            DelayBuffer(self.actions.size, 0) for _ in range(num_envs)
        ]
        self.draws = [self._identity_draw() for _ in range(num_envs)]
        self.position_targets = np.zeros((num_envs, self.actions.size))
        n_head = len(self.robot.head_joint_names)
        self.head_target = np.zeros((num_envs, n_head))
        self.jaw_payload_kg = np.zeros(num_envs)
        self.reset()

    def _index_model(self) -> None:
        joint_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in self.robot.joint_names
        ]
        self.qadr = np.array([self.model.jnt_qposadr[index] for index in joint_ids])
        self.vadr = np.array([self.model.jnt_dofadr[index] for index in joint_ids])
        self.kp = np.zeros(self.actions.size)
        self.kd = np.zeros(self.actions.size)
        self.peak = np.zeros(self.actions.size)
        self.speed = np.zeros(self.actions.size)
        self.rated = np.zeros(self.actions.size)
        for index, name in enumerate(self.robot.joint_names):
            for body in self.description.bodies.values():
                if body.joint is not None and body.joint.name == name:
                    self.kp[index] = body.joint.kp
                    self.kd[index] = body.joint.kd
                    self.peak[index] = body.joint.peak_nm
                    self.speed[index] = body.joint.speed
                    self.rated[index] = body.joint.rated_nm
        self.foot_sites = []
        for leg in ("fl", "fr", "rl", "rr"):
            site = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, f"{leg}_foot_site"
            )
            if site < 0:
                raise ValueError(f"missing {leg}_foot_site")
            self.foot_sites.append(site)
        self.foot_geoms = {f"{leg}_foot" for leg in ("fl", "fr", "rl", "rr")}
        self.trunk_geoms = {
            geom.name
            for body in self.description.bodies.values()
            if body.name in WELDED
            for geom in body.geoms
        }
        self.root_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hip_front")
        self.gyro_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
        self.gyro_adr = self.model.sensor_adr[self.gyro_id]
        self.abduction_index = np.array(
            [index for index, name in enumerate(self.robot.joint_names) if name.endswith("hip_abduction")]
        )
        self.leg_act = np.array([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in self.robot.joint_names
        ])
        self.head_qadr = np.array([
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)]
            for name in self.robot.head_joint_names
        ])
        self.head_vadr = np.array([
            self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)]
            for name in self.robot.head_joint_names
        ])
        self.head_act = np.array([
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in self.robot.head_joint_names
        ])
        self.head_default = np.array(
            [self.robot.head_joint_spec(name).default_rad for name in self.robot.head_joint_names]
        )
        self.head_lower = np.array(
            [self.robot.head_joint_spec(name).lower_rad for name in self.robot.head_joint_names]
        )
        self.head_upper = np.array(
            [self.robot.head_joint_spec(name).upper_rad for name in self.robot.head_joint_names]
        )
        self.head_kp = np.array([
            next(
                body.joint.kp
                for body in self.description.bodies.values()
                if body.joint is not None and body.joint.name == name
            )
            for name in self.robot.head_joint_names
        ])
        self.head_kd = np.array([
            next(
                body.joint.kd
                for body in self.description.bodies.values()
                if body.joint is not None and body.joint.name == name
            )
            for name in self.robot.head_joint_names
        ])
        self.head_peak = np.array([
            self.robot.head_joint_spec(name).peak_nm for name in self.robot.head_joint_names
        ])
        self.head_speed = np.array([
            self.robot.head_joint_spec(name).no_load_rad_s for name in self.robot.head_joint_names
        ])
        self.jaw_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "jaw")
        home = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        self.home_qpos = np.array(self.model.key_qpos[home], dtype=float)

    def _identity_draw(self) -> dict:
        return {
            "kp_kd_scale": 1.0,
            "motor_strength": 1.0,
            "voltage_scale": 1.0,
            "action_delay_steps": 0,
            "encoder_bias": np.zeros(self.actions.size),
            "gyro_bias": np.zeros(3),
            "gyro_noise": 0.0,
            "gravity_noise": 0.0,
            "joint_pos_noise": 0.0,
            "joint_vel_noise": 0.0,
        }

    def reset(self, env_ids: np.ndarray | None = None) -> np.ndarray:
        if env_ids is None:
            env_ids = np.arange(self.num_envs)
        for index in np.atleast_1d(env_ids):
            self._reset_one(int(index))
        return self.observations()

    def _reset_one(self, index: int) -> None:
        data = self.data[index]
        mujoco.mj_resetData(self.model, data)
        data.qpos[:] = self.home_qpos
        if self.randomize:
            draw = sample_draw(self.robot, self.rng)
            data.qpos[self.qadr] += self.rng.uniform(
                -0.1, 0.1, size=self.actions.size
            )
            data.qpos[self.qadr] = np.clip(
                data.qpos[self.qadr], self.robot.lower_rad, self.robot.upper_rad
            )
            data.qvel[0:3] = self.rng.uniform(-0.3, 0.3, size=3)
            data.qvel[3:6] = self.rng.uniform(-0.3, 0.3, size=3)
            yaw = float(self.rng.uniform(-math.pi, math.pi))
            data.qpos[3:7] = (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))
            data.qpos[self.head_qadr] = self.rng.uniform(self.head_lower, self.head_upper)
            self.head_target[index] = self.rng.uniform(self.head_lower, self.head_upper)
            self.jaw_payload_kg[index] = float(self.rng.uniform(0.0, 0.25))
        else:
            draw = self._identity_draw()
            self.head_target[index] = self.head_default
            self.jaw_payload_kg[index] = 0.0
        self.draws[index] = draw
        lag = int(draw["action_delay_steps"])
        self.delay[index] = DelayBuffer(self.actions.size, lag)
        default = np.asarray(self.robot.default_position_rad, dtype=float)
        self.delay[index].reset(default)
        self.commands[index] = GaitCommand(self.rng)
        if not self.randomize:
            self.commands[index].gait = "stand"
            self.commands[index].velocity[:] = 0.0
            self.commands[index].pose[:] = 0.0
            self.commands[index].phase = 0.0
        self.last_action[index] = 0.0
        self.air_time[index] = 0.0
        self.previous_qd[index] = 0.0
        self.step_count[index] = 0
        mujoco.mj_forward(self.model, data)

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=float).reshape(self.num_envs, self.actions.size)
        reward = np.zeros(self.num_envs)
        terminated = np.zeros(self.num_envs, dtype=bool)
        truncated = np.zeros(self.num_envs, dtype=bool)
        for index in range(self.num_envs):
            raw = np.clip(action[index], -ACTION_CLIP, ACTION_CLIP)
            target = np.asarray(
                joint_position_targets(
                    raw,
                    default_rad=self.robot.default_position_rad,
                    lower_rad=self.robot.lower_rad,
                    upper_rad=self.robot.upper_rad,
                    scale_rad=self.actions.scale_rad,
                    clip=ACTION_CLIP,
                ),
                dtype=float,
            )
            self.position_targets[index] = target
            data = self.data[index]
            draw = self.draws[index]
            kp = self.kp * float(draw["kp_kd_scale"])
            kd = self.kd * float(draw["kp_kd_scale"])
            peak = self.peak * float(draw["motor_strength"])
            speed = self.speed * float(draw["voltage_scale"])
            for _ in range(DECIMATION):
                delayed = self.delay[index].push(target)
                q = data.qpos[self.qadr] - np.asarray(draw["encoder_bias"])
                qd = data.qvel[self.vadr]
                leg_torque = impedance_torque(q, qd, delayed, kp, kd, peak, speed)
                data.ctrl[self.leg_act] = leg_torque
                hq = data.qpos[self.head_qadr]
                hqd = data.qvel[self.head_vadr]
                data.ctrl[self.head_act] = impedance_torque(
                    hq, hqd, self.head_target[index], self.head_kp, self.head_kd,
                    self.head_peak, self.head_speed,
                )
                self._apply_jaw_payload(data, float(self.jaw_payload_kg[index]))
                mujoco.mj_step(self.model, data)
            previous_action = self.last_action[index].copy()
            self.last_action[index] = raw
            self.commands[index].advance(CONTROL_PERIOD_S)
            self.step_count[index] += 1
            terms = self._reward_inputs(index, previous_action)
            reward[index], _ = total_reward(terms)
            terminated[index] = bool(terms.terminated)
            truncated[index] = self.step_count[index] * CONTROL_PERIOD_S >= EPISODE_LENGTH_S
            if terminated[index] or truncated[index]:
                self._reset_one(index)
        return self.observations(), reward, terminated, truncated, {
            "position_target": self.position_targets.copy(),
        }

    def observations(self) -> np.ndarray:
        return np.stack([self._observation(index) for index in range(self.num_envs)])

    def _observation(self, index: int) -> np.ndarray:
        data = self.data[index]
        draw = self.draws[index]
        command = self.commands[index].as_vector()
        gyro = data.sensordata[self.gyro_adr : self.gyro_adr + 3].copy()
        if self.randomize:
            gyro = gyro + np.asarray(draw["gyro_bias"]) + self.rng.uniform(
                -float(draw["gyro_noise"]), float(draw["gyro_noise"]), size=3
            )
        gravity = self._gravity(data)
        if self.randomize:
            gravity = gravity + self.rng.uniform(
                -float(draw["gravity_noise"]), float(draw["gravity_noise"]), size=3
            )
        q = data.qpos[self.qadr] - np.asarray(self.robot.default_position_rad)
        qd = data.qvel[self.vadr].copy()
        if self.randomize:
            q = q + self.rng.uniform(-float(draw["joint_pos_noise"]), float(draw["joint_pos_noise"]), size=q.shape)
            qd = qd + self.rng.uniform(-float(draw["joint_vel_noise"]), float(draw["joint_vel_noise"]), size=qd.shape)
        terms = {
            "base_ang_vel": gyro,
            "projected_gravity": gravity,
            "velocity_cmd": command[0:3],
            "pose_cmd": command[3:5],
            "gait_cmd": command[5:9],
            "gait_clock": command[9:11],
            "joint_pos": q,
            "joint_vel": qd,
            "last_action": self.last_action[index],
            "head_joint_pos": data.qpos[self.head_qadr] - self.head_default,
            "head_joint_vel": data.qvel[self.head_vadr],
            "head_joint_target": self.head_target[index] - self.head_default,
        }
        return flat_observation(terms, self.layout)

    def _apply_jaw_payload(self, data: mujoco.MjData, mass_kg: float) -> None:
        """Downward load of a carried object, plus its moment at the 80 mm pad."""

        data.xfrc_applied[self.jaw_id, :] = 0.0
        if mass_kg <= 0.0:
            return
        weight = mass_kg * 9.80665
        data.xfrc_applied[self.jaw_id, 2] = -weight
        data.xfrc_applied[self.jaw_id, 4] = weight * 0.08

    def _gravity(self, data: mujoco.MjData) -> np.ndarray:
        rotation = data.xmat[self.root_id].reshape(3, 3)
        return rotation.T @ np.array([0.0, 0.0, -1.0])

    def _reward_inputs(self, index: int, previous_action: np.ndarray) -> RewardInputs:
        data = self.data[index]
        command = self.commands[index]
        gravity = self._gravity(data)
        rotation = data.xmat[self.root_id].reshape(3, 3)
        pitch = math.atan2(-rotation[2, 0], math.sqrt(rotation[2, 1] ** 2 + rotation[2, 2] ** 2))
        contact, nonfoot, trunk_contact, self_collision = self._contacts(data)
        self.air_time[index] = np.where(contact, 0.0, self.air_time[index] + CONTROL_PERIOD_S)
        qd = data.qvel[self.vadr].copy()
        qdd = (qd - self.previous_qd[index]) / CONTROL_PERIOD_S
        self.previous_qd[index] = qd
        gyro = data.sensordata[self.gyro_adr : self.gyro_adr + 3]
        speeds = np.zeros(4)
        for foot_index, site_id in enumerate(self.foot_sites):
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(
                self.model, data, mujoco.mjtObj.mjOBJ_SITE, site_id, velocity, 0
            )
            speeds[foot_index] = float(np.linalg.norm(velocity[3:5]))
        return RewardInputs(
            lin_vel_xy=data.qvel[0:2].copy(),
            yaw_rate=float(gyro[2]),
            vel_cmd=command.velocity.copy(),
            height=float(data.qpos[2]),
            height_target=self.stand_height + float(command.pose[0]),
            pitch=pitch,
            pitch_cmd=float(command.pose[1]),
            projected_gravity=gravity,
            ang_vel=np.asarray(gyro, dtype=float),
            vz=float(data.qvel[2]),
            action=self.last_action[index].copy(),
            last_action=previous_action,
            joint_acc=qdd,
            torque=data.actuator_force[self.leg_act].copy(),
            joint_vel=qd,
            rated=self.rated.copy(),
            foot_contact=contact,
            foot_speed=speeds,
            desired_stance=desired_stance(command.gait, command.phase),
            air_time=self.air_time[index].copy(),
            nonfoot_contact=nonfoot,
            self_collision=self_collision,
            q=data.qpos[self.qadr].copy(),
            q_default=np.asarray(self.robot.default_position_rad, dtype=float),
            lower=np.asarray(self.robot.lower_rad, dtype=float),
            upper=np.asarray(self.robot.upper_rad, dtype=float),
            abduction_index=self.abduction_index,
            zero_command=command.zero_command,
            terminated=(
                fallen(gravity, limit=TILT_LIMIT_RAD)
                or trunk_contact
                or not np.isfinite(data.qpos).all()
            ),
        )

    def _contacts(self, data: mujoco.MjData) -> tuple[np.ndarray, bool, bool, bool]:
        feet = np.zeros(4, dtype=bool)
        nonfoot = False
        trunk = False
        self_collision = False
        names = ("fl", "fr", "rl", "rr")
        for contact_index in range(data.ncon):
            geom1 = self.model.geom(data.contact[contact_index].geom1).name
            geom2 = self.model.geom(data.contact[contact_index].geom2).name
            pair = {geom1, geom2}
            if "floor" in pair:
                other = geom2 if geom1 == "floor" else geom1
                if other in self.foot_geoms:
                    feet[names.index(other.split("_", 1)[0])] = True
                else:
                    nonfoot = True
                    if other in self.trunk_geoms:
                        trunk = True
            else:
                self_collision = True
        return feet, nonfoot, trunk, self_collision
