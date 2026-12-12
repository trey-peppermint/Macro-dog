# Macro Dog simulation

CPU MuJoCo model, a velocity task for mjlab, and ONNX export. Geometry and the
observation and action layout come from `macrodog_contract.load_robot()` and
`params/robot.toml`. This package does not keep a second copy of joint order
or the layout.

Nothing in this tree is taken from another robot's meshes. Collision is the
primitive set in `cad/export/robot_model.json`:
one trunk box, a head box, a box on each hip, a capsule on each thigh and
shank, and a sphere for each ball foot. Meshes are not in the repository and
are not loaded.

## Body

The frame is aluminum and PA-CF, with PETG cosmetic shells. The CAD manifest
at `cad/export/robot_model.json` is the inertia source. Its assembled mass is
10.331 kg, under the 10.5 kg cap. Shell mass (1.184 kg) is already inside the
link inertias and is not added again. Shells are not collision geometry, so
they do not change the foot radius or the thigh and shank joint offsets.

The root body is `hip_front`. Both hip modules and the rigid spine are that
one body. The rear legs are jointed to it one hip-spacing behind the front
legs. The head is a fixed child. There is no spine joint and no spine action.
A baseline inertia split remains only for a manifest that is not schema 0.1.0.

The export writes every hip-box origin at +y. On a right leg the link centre
of mass is at -y, so the loader flips that box's y origin. The box then sits
on the abduction link instead of in the same space as the left hip. Sizes,
the foot sphere, and the joint origins are unchanged.

## Joints

Policy order is the contract order: `fl_hip_abduction`, `fl_hip_pitch`,
`fl_knee`, then `fr`, `rl`, and `rr` the same way. There is no per-leg sign
flip. Abduction is +x and hip pitch is +y on every leg.

Positive knee flexion folds the leg backward. The MuJoCo hinge is axis
`0 -1 0` so a positive angle is that flexion. The anatomical axis is still
the lateral y axis. At the default pose the foot sits under the hip.

Action v1 is 12 position offsets in radians at the joint:

`target = clamp(default + scale * clip(action, ±1), joint limits)`

with `scale` from the parameter file (0.25 rad). The 1.5:1 knee ratio is not
applied in this decoder. Joint-side torque, speed, and reflected inertia
already include it. The runtime joint map applies the ratio when it builds an
actuator command.

Observation v2 is 71 floats. The 17-value prefix is `base_ang_vel` (3),
`projected_gravity` (3), `velocity_cmd` (3), `pose_cmd` (2), `gait_cmd` (4),
and `gait_clock` (2). Then `joint_pos`, `joint_vel`, and `last_action`, 12
each, then `head_joint_pos`, `head_joint_vel`, and `head_joint_target`, 6
each. The action stays the 12 leg joints. Head motion is randomized around
the policy, and a jaw payload of 0–250 g is applied on the jaw body.

The exported ONNX file stores that layout in one `macrodog_contract` metadata
entry: layout version, control rate, joint order, observation terms, action
size, the position-offset action, the 0.25 rad scale, `outside_policy`, and
the sha256 of `params/robot.toml`. Normalization is baked into the graph. The
runtime rejects a file whose entry does not match.

## Actuators

RobStride RS02 in impedance mode. Torque is `kp * (q_target - q) - kd * qd`,
clipped to the datasheet torque-speed curve. The hard clamp is peak torque at
the joint (17 N·m at the hips, 25.5 N·m at the knees). Rated torque is a
reward threshold, not the clamp. `actuators.yaml` holds the gains, friction,
the 10–30 ms delay, and the rotor-inertia estimate. The gear ratio is not in
`robot.toml`.

Physics is 200 Hz and the policy is 50 Hz. Solver settings in `scene.xml`
match `macrodog_sim.config`.

## Training

`macrodog-train` is the mjlab 1.6 + rsl_rl entry. Tasks are
`MacroDog-Velocity-Flat` (2048 environments) and `MacroDog-Velocity-Rough`
(1024). Those counts are for a 16 GB RTX 5080, not the 24 GB 4096-environment
figure. The actor is an MLP of widths 512, 256, 128. Normalization is baked
into the ONNX graph; the runtime feeds raw SI units.

Commands are stand, walk, and trot. Gallop has a one-hot slot and a stored
`f_gait`, and it is not sampled. A fall ends the episode. v1 recovery is
operator-assisted: the robot damps and waits. This package does not register
a recovery task.

Install the GPU stack with the `train` extra (`mjlab==1.6.0`, which pins
`rsl-rl-lib==5.4.2`). CI and playback stay on CPU MuJoCo.

```bash
macrodog-build-mjcf --check
macrodog-smoke-train --out logs/smoke
macrodog-play-onnx logs/smoke/smoke.onnx --steps 200
macrodog-train MacroDog-Velocity-Flat
```

## Licenses

Package code is Apache-2.0. Runtime dependencies: MuJoCo (Apache-2.0), NumPy
(BSD-3), ONNX (Apache-2.0), ONNX Runtime (MIT), PyTorch (BSD-3). The training
extra adds mjlab (Apache-2.0) and rsl_rl (BSD-3).
