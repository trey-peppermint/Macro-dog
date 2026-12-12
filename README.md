# Macro Dog

Macro Dog is a clean-room quadruped: two hip modules joined by a rigid spine, about 9.5 kg, with twelve identical RobStride RS02 actuators. This revision is the repository foundation. Nothing here is built, bought, or simulated.

Macro Dog is an independent project. It is not affiliated with Disney, Pollen Robotics, or the third-party Macroduck project, and it does not use their names as branding.

## Hardware baseline

- 3 degrees of freedom per leg: hip abduction, hip pitch, and knee. Ball feet. Hip yaw and ankle are bolt-on interfaces and are not in v1.
- Knees point backward. The knee actuator sits on the hip-pitch axis and drives the knee at 1.5:1 through a belt or linkage.
- Rigid spine, a center bridge on the standard flange shared by the two hip modules.
- 12S LiPo. Motor power leaves a central distribution board on its own conductors. CAN is daisy-chained, and that cable never carries motor power. Two SocketCAN buses, front and rear.
- Compute is a Jetson Orin Nano Super. The depth camera is an Orbbec in the front visor. The control IMU is an LSM6DSV16X, with a BNO085 footprint as a cross-check.
- The locomotion policy runs at 50 Hz. The head, visor, ear-fins, tail mounts, and camera are outside that policy.
- The load-bearing frame is aluminum, carbon-fiber, and PA-CF. Separate PETG shells cover the legs, the bridge, and the head. Those shells are not structure. They are printed within a 250 × 210 × 200 mm bed.
- A one-leg test rig is optional. It is not a bring-up gate. See [docs/BRINGUP.md](docs/BRINGUP.md).

Numbers, joint order, and the observation layout live in [`params/robot.toml`](params/robot.toml) and the `macrodog-contract` package. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) is the narrative. [docs/BOM.md](docs/BOM.md) is the draft bill of materials.

## Shared interfaces

Macro Duck (`github.com/trey-peppermint/Macro-duck`) is a separate project. This repo does not import it. The interfaces both machines can share are defined here:

- RS02 actuator in impedance mode on SocketCAN
- 12S pack with a central motor-power distribution board and a signal-only CAN daisy chain
- Jetson Orin Nano Super as the locomotion host
- Orbbec depth camera, outside the locomotion policy

## Layout

```text
LICENSE                 Apache-2.0
params/robot.toml       single parameter source
contract/               typed loader and obs/action layout
cad/                    reserved workspace member, no geometry yet
sim/                    reserved workspace member, no model yet
runtime/                reserved workspace member, no control loop yet
docs/                   architecture, bill of materials, bring-up
```

Python 3.12. The root `pyproject.toml` is a uv workspace whose members are `contract`, `cad`, `sim`, and `runtime`.

```bash
uv sync
python -c "from macrodog_contract import load_robot; print(load_robot().joint_names)"
```

`load_robot()` reads `params/robot.toml` at the repo root. It finds that file by walking up from the package and from the working directory. Pass a path when the process is not started inside the repo. Joint names are `fl`, `fr`, `rl`, `rr` times `hip_abduction`, `hip_pitch`, `knee`, in that order. `observation_layout_for` and `action_layout_for` are the layout hooks the sim and the runtime share.

## Licence

Code, hardware, and documentation in this repository are Apache-2.0. See [LICENSE](LICENSE).

The licensed Work includes CAD source, generated STEP, STL, and 3MF files, drawings, wiring diagrams, PCB files, and the bill of materials, when those files exist. The patent grant covers that Work. This revision does not yet contain CAD or PCB files.

OpenCascade, used by build123d, is an approved build-time-only exception. It is LGPL-2.1, installed unmodified on a build machine, not shipped on the robot, and not copied into this repository. It does not change the Apache-2.0 licence of our code or of exported parts.

No CC-NC asset belongs in this repo. Microduck STL meshes are CC BY-NC-SA and are not used. No third-party robot mesh, CAD, URDF, or MJCF is copied here. Purchased parts, when they are modelled, are simple envelopes drawn from datasheet dimensions.

## Not in this revision

No CAD solids, MuJoCo model, runtime loop, tests, or CI workflows. `cad/`, `sim/`, and `runtime/` exist so the workspace resolves.
