# SPDX-License-Identifier: Apache-2.0

"""Print the compiled model. A viewer is optional and needs a display."""

from __future__ import annotations

import argparse

import mujoco

from macrodog_sim.paths import SCENE_XML


def summarize() -> str:
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    joints = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index)
        for index in range(model.njnt)
    ]
    lines = [
        f"bodies {model.nbody}  joints {model.njnt}  actuators {model.nu}",
        f"mass_kg {float(model.body_mass.sum()):.4f}",
        f"timestep {model.opt.timestep}",
        "joints " + ", ".join(name or "?" for name in joints),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize the Macro Dog MuJoCo model.")
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args(argv)
    print(summarize())
    if args.viewer:
        model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
        data = mujoco.MjData(model)
        mujoco.viewer.launch(model, data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
