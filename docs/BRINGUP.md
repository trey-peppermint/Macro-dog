# Bring-up

The robot is not built. This is the order to use when it is. The one-leg rig at the end is optional. It is not a gate, and these stages do not wait on it.

Shells are cosmetic. The PETG covers for the legs, the bridge, and the head are not needed to scan the bus, stand, or walk. They are not structure.

Parameters and joint order come from [`params/robot.toml`](../params/robot.toml) through `macrodog_contract.load_robot()`. Do not type a second joint list.

## Safety

- Motor power leaves the central distribution board on a dedicated pair per actuator. The CAN daisy chain is signal only. Before any supply is connected, confirm no motor voltage is present on a CAN connector.
- The hardware e-stop must drop motor power with the computer off or crashed. Logic power stays up so the Jetson and the log survive.
- Charge the 6S packs outside the robot, in a LiPo bag, on a balance charger. Do not charge them in the chassis.
- Actuators stay unpowered until a person is at the e-stop. The first motion is one joint, at low impedance gain, with the robot supported.
- Head, visor, ear-fins, tail, and the Orbbec are not part of the locomotion policy. A camera fault is not a reason to command the legs.

## Stages

1. **Continuity.** Pack leads land on the main fuse and the motor switch. Each actuator power pair lands on the distribution board. CAN is daisy-chained on `can0` (front, ids 11–13 and 21–23) and `can1` (rear, ids 31–33 and 41–43).
2. **Logic only.** Motor switch open. The Jetson boots. The LSM6DSV16X answers on SPI. Opening and closing the e-stop does not reset the computer.
3. **Bus scan.** Motor power on, gains at zero, robot supported. Both buses show the twelve ids in the parameter file. A missing id stops the bring-up.
4. **One joint.** Low stiffness and damping on a single actuator. Confirm the sign against the frame convention in the architecture note: positive hip pitch moves the thigh rearward, positive knee flexion folds the knee backward. Record any motor invert in the runtime wiring file, not in `params/robot.toml`.
5. **Hung on a stand.** All twelve joints, still supported, through a slow sweep inside the joint ranges.
6. **Stand.** Weight on the feet, default pose from the parameter file, operator at the e-stop.
7. **Tethered walk.** Operator-assisted recovery only. v1 has no learned recovery policy on the hardware.

Stop if the pack is at or below the trip voltage in the parameter file (39.6 V), if a joint leaves its range, or if the e-stop does not remove motor power.

## Optional one-leg rig

A bench with three RS02 actuators, one CAN adapter, a 48 V supply, and one leg's parts can measure torque-speed, thermal rise at a trot-level torque, bearing load, CAN loss, and the voltage spike when the motor switch opens under motion. Those measurements would replace estimates. They are not required before the stages above.

The rig uses the same actuator, the same 1.5:1 knee drive, and the same rule that CAN does not carry motor power. It does not need the cosmetic shells, the second hip module, the Jetson vision camera, or the spine bridge.
