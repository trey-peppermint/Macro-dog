# Provenance

Geometry in this package is generated from `params/robot.toml` by `macrodog_cad`.
No third-party STEP, STL, BREP, or mesh was opened or copied. Microduck and
Pollen meshes were not used. Purchased parts are envelopes (a box or a
cylinder) with a published mass, not vendor solids.

OpenCascade arrives only as the unmodified library inside the build123d
0.14.0 wheel. It is a build-time tool. It is not copied into this repository
and it is not shipped on the robot.

Numbers below are the figures the envelopes use. They are not drawings.

## RobStride RS02

- Envelope: cylinder, diameter 78.5 mm, length 45.5 mm. That bounds the
  published square face.
- Mass override: 0.405 kg, from `params/robot.toml` (`actuator.mass_kg`).
- Gear ratio 7.75 is published. Rotor inertia is not published, so
  `armature_kg_m2` in the manifest is null.
- Sources checked 2026-12-12: Seeed and AIFITLAB listings give
  78.5 × 78.5 × 45.5 mm and 405 g. The RobStride manual also states Φ58 mm
  and 380 g. The envelope follows the square listing and the parameter-file
  mass. The conflict is recorded here so it is not silently averaged.

## Compute and camera

- Jetson Orin Nano Super developer kit envelope: 103 × 90.5 × 34.8 mm,
  mass override 0.176 kg (NVIDIA developer-kit dimensions, 176 g).
- Orbbec Gemini 2 envelope inside the visor: 90 mm across the face (Y),
  25 mm tall (Z), 30 mm deep (X), mass override 0.098 kg. This is an
  envelope assumption for that camera, not an Orbbec solid.

## Bearings

ISO 15 thin-section bearings, steel density 7800 kg/m³, no mass override:

- 6806, hip abduction on the frame: 30 × 42 × 7 mm
- 6810, hip pitch: 50 × 65 × 7 mm
- 6802, knee shaft, two per leg: 15 × 24 × 5 mm

## Materials

Densities in kg/m³, used when a part has no mass override:

| Material | Density | Role |
| --- | ---: | --- |
| aluminum | 2700 | plates, pulleys, flanges |
| carbon_fiber | 1600 | spine tubes, shank tubes |
| pa_cf | 1200 | printed structural housings |
| petg | 1270 | cosmetic shells |
| tpu | 1210 | foot tread |
| steel | 7800 | bearings |

## Estimates, not datasheets

- Battery box 128 × 82 × 28 mm. Mass is `battery.mass_kg` from the parameter file (1.05 kg), not density times that box.
- IMU puck, mass override 0.008 kg.
- Harness allowance 0.18 kg and fastener allowance 0.12 kg. These are budgets, not weighed hardware.
- Pulley radii 16 mm and 24 mm (1.5:1) and belt width are layout choices that match `knee_ratio`.
