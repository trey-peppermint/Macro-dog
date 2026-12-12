# Bill of materials v0.1

Draft for the architecture in [ARCHITECTURE.md](ARCHITECTURE.md). Prices are US-facing figures from the 2026-12-12 sizing note, or they are marked estimate or not listed. Nothing has been ordered. Shipping, tax, and duty are excluded. Product URLs are not attached in this draft.

The one-leg rig is optional. It is not required to build or bring up the robot.

The load-bearing frame is aluminum, carbon-fiber, and PA-CF. PETG shells are a separate cosmetic line and are not structure.

Lines that the earlier draft priced for a Raspberry Pi 5 are not in this bill: the Pi 5, its cooler and microSD, a CAN HAT, a Pi camera, and a 5 V regulator chosen for that Pi.

## ACT — actuators

| ID | Item | Qty | Unit | Ext | US source | Alternate | Status | Date | Notes |
|---|---|---|---|---|---|---|---|---|---|
| ACT-01 | RobStride RS02, impedance, CAN | 12 | $145 | $1,740 | Seeed Studio | Robotopian, AIFITLAB | Listed | 2026-12-12 | One part number for every leg joint. Same figure as `actuator.price_usd`. Not used on the head |
| ACT-02 | Feetech ST-3215-C018, 12 V serial-bus servo | 4 | — | — | — | — | Not listed | — | Head yaw, pitch, roll, and the torque-limited jaw. Ids 1, 2, 3, and 6 on `head_uart`. 30 kg·cm stall, 55 g. Price not in the sizing note |
| ACT-03 | Feetech ST-3032-C001, 6 V serial-bus servo | 2 | — | — | — | — | Not listed | — | Left and right ears, ±90°. Ids 4 and 5. 4.5 kg·cm stall, 20 g. Price not in the sizing note |

Actuator subtotal: **$1,740**.

## MECH — load-bearing structure

Estimates from the sizing note. The filament line is PA-CF for parts that carry load. The note's $100 filament bucket was "PA-CF or PETG"; PETG is no longer in this group.

| ID | Item | Qty | Unit | Ext | US source | Alternate | Status | Date | Notes |
|---|---|---|---|---|---|---|---|---|---|
| MECH-01 | PA-CF filament for load-bearing printed parts | 1 | $100 | $100 | Typical spool vendor | — | Estimate | 2026-12-12 | Not the cosmetic shells |
| MECH-02 | Laser-cut aluminum plate | 1 | $200 | $200 | SendCutSend | — | Estimate | 2026-12-12 | Hip frames and cut structure |
| MECH-03 | Carbon-fiber tube, spine bridge | 1 pair | $50 | $50 | Rock West Composites | — | Estimate | 2026-12-12 | Two tubes, priced as a pair in the sizing note |
| MECH-04 | Bearings | 1 | $60 | $60 | McMaster-Carr | — | Estimate | 2026-12-12 | Support bearings at the joints |
| MECH-05 | Knee belt or linkage sets | 4 | — | $140 | SDP/SI | — | Estimate | 2026-12-12 | 1.5:1 remote knee. The sizing note priced four sets at $140. Belt versus linkage is not chosen |
| MECH-06 | Screws, heat-set M3/M4 inserts, nylon locknuts | 1 | $70 | $70 | McMaster-Carr | — | Estimate | 2026-12-12 | Locknuts on the dynamic joints. Hex-driver clearance is checked on the fastener approaches |
| MECH-07 | Ball feet, TPU tread, and replaceable TPU drop bumpers | 4 | — | $20 | — | — | Estimate | 2026-12-12 | 40 mm ball with a high-friction TPU tread. Belly, corner, and nose/chin skids are replaceable TPU. No ankle |
| MECH-08 | Dorsal gantry tether / carry handle | 1 | — | — | — | — | Not listed | — | Bolted into the structural chassis, not only the plastic shell |
| MECH-09 | TPU jaw grip pads | 1 | — | — | — | — | Not listed | — | Printed pads on the hinged jaw |

Structure subtotal: **$640** estimate.

## SHL — cosmetic shells

Not structure. Not required for bring-up.

| ID | Item | Qty | Unit | Ext | US source | Alternate | Status | Date | Notes |
|---|---|---|---|---|---|---|---|---|---|
| SHL-01 | PETG shells for legs, bridge, and head | 1 set | — | — | — | — | Not listed | — | Bed 250 × 210 × 200 mm, walls 2.5–3 mm, 0.2–0.3 mm shell fit. Visor flanges close the side slivers. The tail is a mount, not a shell actuator. Price was not split out of the old filament bucket |
| SHL-02 | Recessed LED eye rings or dual small OLED eyes | 1 | — | — | — | — | Not listed | — | Recessed in the head shell. Outside the locomotion action |
| SHL-03 | Debug-port cover | 1 | — | — | — | — | Not listed | — | External cover over USB-C, Ethernet, and CAN |

## PWR — pack and distribution

The distribution board is the central motor-power board. CAN does not ride on it as a power daisy chain.

| ID | Item | Qty | Unit | Ext | US source | Alternate | Status | Date | Notes |
|---|---|---|---|---|---|---|---|---|---|
| PWR-01 | 6S 3300 mAh 30C LiPo | 2 | $33.99 | $67.98 | CNHL US warehouse | — | Listed | 2026-12-12 | Series pair makes the 12S pack. The note rounded the pair to $68 |
| PWR-02 | Dual balance charger | 1 | $90 | $90 | Hobby charger vendor | — | Estimate | 2026-12-12 | Packs are charged outside the robot |
| PWR-03 | Anti-spark main switch, 60 V class | 1 | $40 | $40 | Flipsky Antispark Switch Pro | Sealed contactor | Listed | 2026-12-12 | Note's range was $33 to $40 |
| PWR-04 | Fuses and holders, at least 58 V DC | 1 | $40 | $40 | DigiKey | Mouser | Estimate | 2026-12-12 | 50 A main, 30 A per hip-module branch. Part numbers not chosen. 32 V automotive fuses are not acceptable |
| PWR-05 | Guarded latched E-stop, rear/top | 1 | $42 | $42 | — | — | Estimate | 2026-12-12 | Physically cuts the motor bus. Jetson and logic stay up. The latched state is in every hardware sample. Part not chosen |
| PWR-12 | Panel-mount charge and shore-power port | 1 | — | — | — | — | Not listed | — | Rear/side torso. Packs are still balance-charged outside the robot |
| PWR-13 | Motor-bus cooling fan and mount | 1 | — | — | — | — | Not listed | — | Dedicated Jetson and distribution-board intake and exhaust |
| PWR-06 | Wire and connectors | 1 | $50 | $50 | — | — | Estimate | 2026-12-12 | 10 AWG pack, 12 AWG hip branches, 16 AWG to each leg, then a separate power pair per actuator. XT90-S |
| PWR-07 | Bus capacitors and TVS clamp | 1 | $15 | $15 | DigiKey | Mouser | Estimate | 2026-12-12 | On the switched motor bus |
| PWR-08 | Central power distribution board | 1 | $25 | $25 | — | — | Estimate | 2026-12-12 | Motor power only, star topology |
| PWR-09 | Pack voltage and current monitor | 1 | $20 | $20 | DigiKey | Mouser | Estimate | 2026-12-12 | INA228-class, 85 V, external shunt. Estimate in the sizing note |
| PWR-10 | Cell alarms and LiPo bag | 1 | $25 | $25 | — | — | Estimate | 2026-12-12 | One alarm per 6S pack |
| PWR-11 | Logic supply for the Jetson | 1 | — | — | — | — | Not listed | — | Upstream of the motor switch. Part not frozen |

Power subtotal of priced lines: **$414.98**. PWR-11 has no price.

## CPU — computer, buses, and sensors

| ID | Item | Qty | Unit | Ext | US source | Alternate | Status | Date | Notes |
|---|---|---|---|---|---|---|---|---|---|
| CPU-01 | Jetson Orin Nano Super developer kit | 1 | $399 | $399 | NVIDIA listing cited in the sizing note | — | Listed | 2026-12-12 | Locomotion host. Not a Pi 5 |
| CPU-02 | LSM6DSV16X breakout, SPI | 1 | $24.54 | $24.54 | SparkFun | — | Listed | 2026-12-12 | Primary IMU on a rigid mount near the torso center of mass, away from motor phase wires and the buck converters. The BNO085 footprint stays a cross-check |
| CPU-03 | 40 mm 3–5 W speaker, small amplifier, and compact USB microphone | 1 | $35 | $35 | — | — | Estimate | 2026-12-12 | Outside the locomotion policy. Speaker sits in a grille cavity. The microphone is recessed, with an acoustic port and a vibration isolator. Exact amplifier and microphone boards are not chosen |
| CPU-04 | Bluetooth gamepad | 1 | $40 | $40 | — | — | Estimate | 2026-12-12 | Teleop and soft stop |
| CPU-05 | Orbbec depth camera | 1 | — | — | — | — | Not listed | — | Front visor. Outside the policy. Model not frozen |
| CPU-06 | SocketCAN interface | 2 | — | — | — | — | Not listed | — | One for `can0`, one for `can1`. Part not frozen. A Pi CAN HAT is not the baseline |

Computer subtotal of priced lines: **$498.54**. CPU-05 and CPU-06 have no price.

## Priced lines

| Group | Priced extended |
|---|---|
| ACT | $1,740.00 |
| MECH | $640.00 |
| PWR, excluding the unpriced logic supply | $414.98 |
| CPU, excluding the camera and the CAN interfaces | $498.54 |
| **Priced subtotal** | **$3,293.52** |

That subtotal is not a core-build cost. It does not include the PETG shells, the Orbbec, the two SocketCAN interfaces, the Jetson logic supply, the head-bus servos, the gantry loop, or the charge port. Contingency is not applied until those lines have prices. The earlier note's about-$3,200 core and about-$3,670 with contingency were for the Pi-based draft and are not this bill.

## Optional

The rig below is optional. Skipping it does not block the robot.

| ID | Item | Qty | Unit | Ext | US source | Alternate | Status | Date | Notes |
|---|---|---|---|---|---|---|---|---|---|
| RIG-01 | RobStride RS02 | 3 | $145 | $435 | Seeed Studio | Robotopian, AIFITLAB | Listed | 2026-12-12 | One leg |
| RIG-02 | CAN adapter for the bench | 1 | $25 | $25 | — | — | Estimate | 2026-12-12 | Setup adapter from the sizing note |
| RIG-03 | 48 V bench supply | 1 | $70 | $70 | — | — | Estimate | 2026-12-12 | |
| RIG-04 | One leg's parts and a stand | 1 | $100 | $100 | — | — | Estimate | 2026-12-12 | |
| OPT-01 | Spare RS02 | 2 | $145 | $290 | Seeed Studio | Robotopian, AIFITLAB | Listed | 2026-12-12 | Not required |
| OPT-02 | Second 6S pair | 2 | $33.99 | $67.98 | CNHL US warehouse | — | Listed | 2026-12-12 | Not required |
| OPT-03 | BNO085 breakout | 1 | $29.50 | $29.50 | Adafruit | — | Listed | 2026-12-12 | Optional purchase. The footprint on the board is the baseline cross-check; buying the breakout is not |

Optional rig subtotal: **$630** estimate, matching the sizing note's round figure ($435 + $25 + $70 + $100).
