# Architecture v0.1

Macro Dog is two identical hip modules joined by a rigid center bridge. Each hip module carries a left leg and a right leg. v1 has 12 policy joints, ball feet, and no spine joint. Nothing in this revision has been built or measured.

The typed values are [`params/robot.toml`](../params/robot.toml). `macrodog_contract.load_robot()` is the only loader. Degrees and millimetres in that file become radians and metres on the loaded object. This document is the narrative for those values. Where a figure below is not in the parameter file, its kind is marked.

Kinds:

- **Decision.** Locked for v1.
- **Listed.** Taken from a vendor page in the 2026-12-12 sizing note. Not re-checked for this revision, and nothing was purchased.
- **Calculated.** Follows from the sizing note's assumptions.
- **Estimate.** Judgment, to be replaced by CAD, sim, or a bench measurement.

## What this revision locks

| Topic | v1 choice |
|---|---|
| Class | 9.5 kg nominal, 10.5 kg design cap |
| Actuator | 12 × RobStride RS02, one part number, impedance mode |
| Leg | Hip abduction, hip pitch, knee. Ball foot. Yaw and ankle are bolt-on interfaces and are not in v1 |
| Knee | Backward. Actuator on the hip-pitch axis, 1.5:1 belt or linkage |
| Spine | Rigid center bridge on the standard flange |
| Pack | 12S LiPo, two 6S packs in series |
| Power | Central distribution board for motor power. CAN is the only daisy chain, and it never carries motor power |
| Buses | Two SocketCAN buses, 1 Mbit/s: `can0` front, `can1` rear |
| Compute | Jetson Orin Nano Super. Not a Raspberry Pi 5 |
| Camera | Orbbec depth camera in the front visor, outside the locomotion policy |
| IMU | LSM6DSV16X on SPI. BNO085 footprint is a cross-check |
| Rate | 50 Hz. Head, visor, ear-fins, and tail mounts are outside the policy |
| Structure | Load-bearing frame is aluminum, carbon-fiber, and PA-CF |
| Shells | Separate PETG covers for the legs, the bridge, and the head. Not structure. Bed 250 × 210 × 200 mm |
| One-leg rig | Optional. Not a bring-up gate |

Macro Duck is a separate repository. This repo does not import it. The shared interfaces are [below](#shared-interfaces).

## Baseline

| Parameter | Value | Kind |
|---|---|---|
| Degrees of freedom | 3 per leg, 12 policy joints | Decision |
| Joint order | `fl`, `fr`, `rl`, `rr`, and within a leg `hip_abduction`, `hip_pitch`, `knee` | Decision |
| Frame | x forward, y left, z up. Root link is the front hip module. The IMU is a rigid mount near the torso center of mass | Decision |
| Thigh, shank | 0.200 m, 0.200 m | Baseline |
| Foot | Ball, 0.040 m diameter | Decision |
| Hip spacing | 0.450 m fore-aft. Abduction axis at y = ±0.055 m. Abduction offset 0.070 m. Track 0.250 m | Baseline. Track is `2 * (0.055 + 0.070)` |
| Standing pose | Abduction 0°. Hip pitch 45.5° (thigh rearward). Knee flexion 91°. Hip pitch is half the knee flexion so the foot sits under the hip | Decision for the shape. The sizing note rounded 45.5° to 45.6° |
| Hip height | Hip-to-ball-centre is `(0.200 + 0.200) * cos(45.5°)`, about 0.280 m. Adding the 0.020 m foot radius is about 0.300 m | Calculated from the stored pose |
| Joint ranges | Abduction ±45°. Hip pitch ±120°. Knee flexion 20° to 155° | Baseline |
| Actuator | RS02: 17 N·m peak, 6 N·m rated, 0.405 kg, 24 V to 60 V, 410 rpm no-load at 48 V | Listed |
| Joint speed at 44.4 V | About 39.7 rad/s at the hip. About 26.5 rad/s at the knee after the 1.5 ratio | Calculated, rounded in the parameter file |
| Knee torque at the joint | 25.5 N·m peak, 9 N·m rated | Calculated (actuator × 1.5) |
| Control | Impedance inside the actuator. Host targets at 50 Hz | Decision |
| Mass | 9.5 kg nominal, 10.5 kg cap | Estimate for the cap; class is a decision |
| Pack | 44.4 V nominal, 39.6 V to 50.4 V, 3.3 Ah, about 146 Wh, 1.05 kg. Warn at 42.0 V, trip at 39.6 V | Listed pack and voltage; energy is 44.4 × 3.3 |

A symmetric stand puts the knee about 0.143 m behind the hip (`0.200 * sin(45.5°)`).

## Frames and joint order

`RobotParams.joint_names` is the only joint list. Do not retype it.

| Index | Name | Bus | CAN id | Axis at the joint |
|---|---|---|---|---|
| 0 | `fl_hip_abduction` | can0 | 11 | +x |
| 1 | `fl_hip_pitch` | can0 | 12 | +y |
| 2 | `fl_knee` | can0 | 13 | +y |
| 3 | `fr_hip_abduction` | can0 | 21 | +x |
| 4 | `fr_hip_pitch` | can0 | 22 | +y |
| 5 | `fr_knee` | can0 | 23 | +y |
| 6 | `rl_hip_abduction` | can1 | 31 | +x |
| 7 | `rl_hip_pitch` | can1 | 32 | +y |
| 8 | `rl_knee` | can1 | 33 | +y |
| 9 | `rr_hip_abduction` | can1 | 41 | +x |
| 10 | `rr_hip_pitch` | can1 | 42 | +y |
| 11 | `rr_knee` | can1 | 43 | +y |

Ids within a leg follow abduction, pitch, knee. The same numeric limits apply to every leg. There is no per-leg sign invert in the parameter file. A measured motor direction, once bring-up has one, belongs in the runtime wiring file.

Sign convention, body frame:

- Positive hip abduction is the right-hand sense about +x. It abducts a left leg and adducts a right leg.
- Positive hip pitch swings the thigh rearward.
- Positive knee is flexion, folding the knee backward. Zero flexion would be a straight leg. The standing value is 91°, inside the 20° to 155° range.

The rear hip module is the front module rotated 180° about z, so both abduction actuators face the spine. Knee direction stays a software choice on that symmetric hardware. v1 chooses knees backward.

A later spine pitch joint would be appended after `rr_knee`. v1 does not have it. The loader will not produce a 13th name.

## Leg, spine, and bolt-on interfaces

Each hip module is one transverse frame with a left leg and a right leg. It exposes three interfaces:

- **Mechanical.** One standard spine flange, and one accessory face for a head or tail mount.
- **Power.** Motor conductors from the central distribution board. Not a daisy chain through the actuators.
- **Data.** One SocketCAN bus for the six actuators on that module.

The spine is a rigid center bridge bolted to those flanges. v1 does not actuate it. An articulated spine would have to reuse the same flange; it is not part of this design.

The legs hang under the body. Abduction is fixed to the frame. Hip pitch is on the abduction yoke and drives the thigh. The knee actuator is coaxial with hip pitch, on the hip axis, and drives the knee through a 1.5:1 belt or linkage inside the thigh. The ratio is `leg.knee_ratio` in the parameter file. Joint-side torque and speed already include it. The action decoder does not apply it again.

Bolt-on interfaces, present as mounting intent and absent from the 12-joint list:

- **Hip yaw.** A stage between the frame and the abduction actuator. v1 mounts the abduction actuator where that stage would sit.
- **Ankle.** The shank end flange. v1 bolts the ball foot there. A later ankle replaces the foot.

The flange bolt pattern is a CAD decision. This revision does not freeze a hole count.

## Shared interfaces

These four interfaces are the ones a Macro Duck can implement without this repository importing that one. They are named in `params/robot.toml` under `[interfaces]`.

### RS02

One part number for every policy joint. The host sends an impedance command: position, velocity, stiffness, damping, and feed-forward torque. The actuator closes that loop. The host rate on the dog is 50 Hz. The bus is SocketCAN at 1 Mbit/s. Motor power comes from the distribution board, not from the CAN cable. The actuator supply range is 24 V to 60 V; the dog's pack sits inside that range.

### 12S SocketCAN power

Two 6S packs in series through an XT90-S service plug. The central board is the only place motor power is distributed, and each actuator's power pair runs back to that board (a star). A fused branch per hip module is part of that star: 50 A main, 30 A on each hip-module branch, both figures from the sizing note and both required to be DC-rated for at least 58 V. CAN may be daisy-chained from actuator to actuator. That cable is signal only.

A machine that shares the interface may use a different number of buses. It still may not put motor power on the CAN cable. The dog uses two buses because twelve actuators on one bus do not leave enough headroom.

Logic power is tapped upstream of the motor switch, so the computer stays up when the e-stop opens.

### Jetson Orin Nano Super

The locomotion host. It is not the Raspberry Pi 5 from the earlier draft. Its mount and its logic supply are independent of motor power. The supply part is not frozen; a 5 V regulator chosen for a Pi is not the baseline.

### Orbbec

A depth camera in the front visor, on USB to the Jetson. It is not an observation term. The model and the price are not frozen.

## Power and e-stop

```text
two 6S packs in series
  -> XT90-S service plug
  -> 50 A main fuse
       -> logic branch, upstream of the motor switch
            Jetson, IMU, Orbbec, audio
       -> e-stop chain -> motor switch
            -> bus capacitors and a TVS clamp
            -> central distribution board
                 -> 30 A branch -> front module
                      -> 16 AWG per leg -> junction -> one power pair per actuator
                 -> 30 A branch -> rear module
                      -> 16 AWG per leg -> junction -> one power pair per actuator

CAN, signal only, daisy-chained:
  can0: Jetson -> fl 11, 12, 13 -> fr 21, 22, 23
  can1: Jetson -> rl 31, 32, 33 -> rr 41, 42, 43
```

Wire sizes from the sizing note, calculated: 10 AWG from the pack to the switch, 12 AWG on each hip-module branch, and 16 AWG to each leg. At the leg, a junction feeds one power pair per actuator. Those pairs do not chain through the next actuator.

Stop tiers:

1. **Damped sink.** Software sets stiffness to zero and leaves damping on.
2. **Drivers disabled.** Software.
3. **Hardware e-stop.** A normally closed loop through a latching button, and a wireless dead-man if one is fitted. Opening the loop drops the motor switch whether or not the computer is running. An actuator CAN timeout is the second path. Logic power stays up.

Packs are removed and balance-charged outside the robot, in a LiPo bag. There is no onboard battery manager. The runtime's low-battery sit-down reads pack voltage from a monitor on the distribution board.

Regeneration is the electrical risk when the motor switch opens while the legs are back-driven. The switched bus has bulk capacitance and a TVS clamp. A brake resistor is added only if a measured spike exceeds 58 V. That measurement is optional bench work, not a gate. See [BRINGUP.md](BRINGUP.md).

Sizing-note power, calculated, not re-derived here: about 65 W standing, about 200 W trotting at 1 m/s, and a 30 A transient peak.

## Compute, vision, and IMU

| Function | v1 | In the 50 Hz policy |
|---|---|---|
| Host | Jetson Orin Nano Super | Yes, it runs the policy |
| CAN | Two SocketCAN interfaces, `can0` and `can1` | Yes, as the actuator buses |
| IMU | LSM6DSV16X, SPI, rigid mount near the torso center of mass, away from motor phase wires and the buck converters | Yes. Gyro and gravity are observation terms |
| IMU cross-check | BNO085 footprint | No. The footprint is for bring-up comparison |
| Camera | Orbbec depth, front visor | No |
| Head bus | Feetech STS on `head_uart`, not CAN and not an RS02. Yaw, pitch, roll, two ears, jaw | No. State and targets are observation terms. They are not actions |
| Head, visor, speaker, microphone, eyes, tail | Mounts and devices on the head. The tail stays a mount | No |

The draft plan's Pi 5, two-channel CAN HAT, and Pi camera are not the baseline.

## Structure and shells

The load-bearing frame is aluminum, carbon-fiber, and PA-CF.

- Aluminum plate for the hip frames and other cut structure.
- Carbon-fiber tube for the spine bridge.
- PA-CF for printed parts that carry joint load, including housings next to the actuators.

PETG is not a structural material. The cosmetic shells are a separate PETG print, limited to a 250 × 210 × 200 mm bed, and they cover the legs, the bridge, and the head. They do not take load, they are not in the mass path of the frame, and the robot can be brought up without them. The visor and the ear-fins sit on the head shell. The tail is a mount on the accessory face.

The 250 × 210 × 200 mm bed is the shell constraint. It is not a claim that every PA-CF part fits that bed.

## Mass and torque headlines

These are the 2026-12-12 sizing-note figures so this document can stand alone. This revision does not include a calculator that regenerates them. Actuator and battery masses are listed. The rest of the mass table is an estimate.

| Subsystem | Mass (kg) | Kind |
|---|---|---|
| 12 actuators × 0.405 kg | 4.86 | Listed |
| Leg structure, 4 × 0.38 kg | 1.52 | Estimate |
| Two hip frames | 0.60 | Estimate |
| Spine bridge and electronics tray | 0.35 | Estimate |
| Battery | 1.05 | Listed |
| Power electronics and harness | 0.35 | Estimate |
| Compute, sensors, audio | 0.20 | Estimate. Was sketched for a smaller computer. The Jetson and Orbbec have not been weighed into this line |
| Shells and skins | 0.30 | Estimate. Cosmetic, not frame |
| Fasteners and miscellaneous | 0.30 | Estimate |
| Nominal total | 9.53 | Estimate |
| Design cap | 10.5 | Decision |
| CAD assembled mass | 10.331 | Generated. `cad/export/robot_model.json`, inertial `source = "cad"`. Shell mass is inside the link inertias and is not added again |

Torque at the motor, from the same note, at the 10.5 kg cap. Calculated.

| Case | Knee motor | Hip pitch | Abduction |
|---|---|---|---|
| Stand | 2.5 N·m (41% of rated) | 1.0 N·m (17%) | 1.8 N·m (30%) |
| Trot at 1 m/s, peak | 7.7 N·m (45% of peak) | 8.1 N·m (48%) | 5.7 N·m (33%), 8.9 N·m (52%) turning |
| Trot at 1 m/s, RMS | 3.9 N·m (64% of rated) | 4.0 N·m (67%) | 2.8 N·m (47%), 4.5 N·m (74%) turning |

Gallop in that note reaches the rated torque and is a burst-only stretch goal, not a v1 requirement. Without the 1.5 knee ratio the same note's trot RMS exceeds the rated torque, which is why the knee drive is remote.

`macrodog_sim.torque_audit` recomputes quasi-static joint torque from the CAD mass and the MuJoCo Jacobian. A trot is a half-sine on one diagonal pair: pair peak `(pi/2)*m*g`, so each foot peaks at `(pi/4)*m*g`, and the RMS of that 50 percent duty half-sine is half the peak. With the 10.331 kg body and a 250 g jaw payload, the worst steady-trot joint is a front knee at 48.5 percent of peak and 68.8 percent of rated. Crouch uses the same foot force in the crouch pose (front knee peak 57.0 percent). Stand-up is that crouch pose with a 0.5 g rise on the pair (front knee peak 85.7 percent, inside the 90 percent push gate). A one-foot catch of `(pi/2)*m*g` reaches 95.4 percent of rear-knee peak. That is still inside the RS02 peak. Replacing all twelve RS02s with RS03s (880 g each) would add about 5.7 kg and break the 10.5 kg cap, so the leg actuator stays the RS02.

## Policy contract

Version 2 is implemented in `macrodog_contract`. For this robot the observation has 71 floats and the action has 12 floats. `observation_layout_for(robot)` and `action_layout_for(robot)` build them from the loaded joint list, so the order cannot be typed again in the sim or the runtime. The action is only the twelve leg joints.

Observation layout. Prefix size 17, then three blocks of N = 12, then three head blocks of H = 6.

| Index | Term | Size | Definition |
|---|---|---|---|
| 0:3 | `base_ang_vel` | 3 | IMU angular velocity in the base frame, rad/s |
| 3:6 | `projected_gravity` | 3 | Unit gravity in the base frame. `[0, 0, -1]` when upright |
| 6:9 | `velocity_cmd` | 3 | `vx` m/s, `vy` m/s, yaw rate rad/s |
| 9:11 | `pose_cmd` | 2 | Body height offset in m, body pitch in rad |
| 11:15 | `gait_cmd` | 4 | One-hot: stand, walk, trot, gallop |
| 15:17 | `gait_clock` | 2 | `sin(2π phase)`, `cos(2π phase)`. Both 0 in stand |
| 17:29 | `joint_pos` | 12 | `q - q_default`, rad, joint order |
| 29:41 | `joint_vel` | 12 | rad/s, joint order |
| 41:53 | `last_action` | 12 | Previous raw action. Zeros on the first tick |
| 53:59 | `head_joint_pos` | 6 | `q - q_default` for `head_yaw`, `head_pitch`, `head_roll`, `ear_left`, `ear_right`, `jaw` |
| 59:65 | `head_joint_vel` | 6 | rad/s, same order |
| 65:71 | `head_joint_target` | 6 | Target minus default. The policy does not write these |

`assemble_observation` places those named blocks into the flat vector. The caller computes each block. A missing or extra block is an error.

Head ranges, chosen so the ears do not sweep into the front cowls: yaw ±75° about +z, pitch −40° to +55° about +y, roll ±40° about +x, ears ±90° about +x, jaw 0° to 45° about +y. Yaw, pitch, and roll use Feetech ST-3215-C018 (30 kg·cm stall). The ears use ST-3032-C001. The jaw uses an ST-3215 torque-limited to 0.45 N·m so a 250 g hold at 80 mm (0.196 N·m) stays inside the limit. Training randomizes those joints and a 0–250 g jaw payload. v1 fall recovery stays operator-assisted damp-and-wait.

The neck bracket is a PA-CF solid bolted to the front pelvis plates. The CAD audit measures 0.25 mm between the bracket spigot and the yaw-ring bore (a radial fit, not a 30 mm float) and 0.30 mm between the bracket and each pelvis plate (the bolt gap). The visor pane overlaps the head shell by about 248 mm³, with the opening smaller than the pane plus alignment tabs, so the side slivers are closed. The jaw pin, each ear pin, and the yaw–pitch–roll stack are fastener or bearing gaps of 0.25 mm. Servo horns close the jaw servo to the jaw pin and each ear servo to its ear. The ears are dog-ear blades on the top-back corners of the skull. The jaw stays at least 0.5 mm off the speaker grille, chin bumper, and camera bezel from closed through 45°. The bridge shell is slotted over the fan and the bay, intake forward and exhaust aft, and the ribs between the slots stay. The same audit requires the whole robot, legs included, to be one connected solid at a 0.5 mm fit, and it rejects any non-mating overlap above 1 mm³ other than the visor flange. Cosmetic shells stay out of the foot and leg collision geoms.

The rear/top e-stop is a guarded latch that cuts the motor bus and leaves the Jetson up. Every hardware sample carries pack voltage and that latched state. Hardware mode does not enter walk without a policy whose ONNX `macrodog_contract` metadata matches this layout, including `head_joint_names`.

The action is a joint position offset, in the same joint order, in radians at the joint:

`target = clamp(default + scale * clip(action), joint limits)`

`scale` is `policy.action_scale_rad` (0.25 rad as the starting value). `joint_position_targets` is the shared decoder. Joint limits in v1 are the ranges in the parameter file; a softer margin is not typed yet. Stiffness, damping, and feed-forward torque are not in the parameter file. The knee ratio is not applied in the decoder.

The camera, head, visor, ear-fins, and tail are not terms and are not actions.

## Licensing

Apache-2.0 for code, hardware, and documentation. The scope note is in the [README](../README.md). OpenCascade through build123d is an approved unmodified build-time exception and is not vendored here. No CC-NC asset and no copied robot mesh belongs in the repo. Microduck STLs are CC BY-NC-SA and are not used.

## Optional one-leg rig

A single-leg bench (three actuators, a CAN adapter, a bench supply, and one leg's parts) is optional. It is recorded in the parameter file as `bringup.one_leg_rig = "optional"` and in the [bill of materials](BOM.md). Bring-up of the robot does not wait on it. The procedure is in [BRINGUP.md](BRINGUP.md).

## Not in this revision

No CAD solids, collision geometry, MuJoCo model, runtime loop, or CI. Bolt patterns, PA-CF bed limits, the Orbbec model, the Jetson logic supply, the SocketCAN adapter part, fuse part numbers, and the belt-versus-linkage choice are unset. Actuator bearing load, rotor inertia, backlash, the torque-speed curve, and CAN timeout behavior are unverified.

Parameter tables in `params/robot.toml`: `robot`, `frames`, `leg`, `body`, `joints`, `actuator`, `bus`, `can_ids`, `battery`, `pdb`, `compute`, `camera`, `imu`, `structure`, `shell`, `policy`, `bolt_on`, `bringup`, `interfaces`.
