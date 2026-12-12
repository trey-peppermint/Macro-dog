# SPDX-License-Identifier: Apache-2.0

"""Flat scene and the fixed-seed evaluation scenes."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from macrodog_sim.config import (
    GRAVITY,
    PHYSICS_TIMESTEP_S,
    SIM_CONE,
    SIM_INTEGRATOR,
    SIM_ITERATIONS,
    SIM_LS_ITERATIONS,
)
from macrodog_sim.model.build_mjcf import contact_parameters
from macrodog_sim.paths import SCENE_XML, SCENES_DIR

_OPTION = (
    f'<option timestep="{PHYSICS_TIMESTEP_S}" '
    f'gravity="{GRAVITY[0]} {GRAVITY[1]} {GRAVITY[2]}" '
    f'integrator="{SIM_INTEGRATOR}" cone="{SIM_CONE}" '
    f'iterations="{SIM_ITERATIONS}" ls_iterations="{SIM_LS_ITERATIONS}"/>'
)


def _floor_attrs() -> str:
    contact = contact_parameters()
    friction = " ".join(str(value) for value in contact["friction"])
    solref = " ".join(str(value) for value in contact["solref"])
    return (
        f'friction="{friction}" solref="{solref}" condim="{int(contact["condim"])}" '
        'contype="1" conaffinity="1"'
    )


def flat_scene() -> str:
    attrs = _floor_attrs()
    return f"""<mujoco model="macro_dog_scene">
  <include file="robot.xml"/>
  {_OPTION}
  <visual>
    <headlight ambient="0.4 0.4 0.4" diffuse="0.8 0.8 0.8"/>
  </visual>
  <asset>
    <texture name="checker" type="2d" builtin="checker" width="512" height="512" rgb1="0.35 0.42 0.32" rgb2="0.22 0.26 0.2"/>
    <material name="ground" texture="checker" texrepeat="8 8" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="8 8 0.1" material="ground" {attrs}/>
  </worldbody>
</mujoco>
"""


def rough_scene() -> str:
    """Boxes up to 3 cm, seed 0. The spawn patch at the origin is flat."""

    rng = np.random.default_rng(0)
    attrs = _floor_attrs()
    geoms = [
        f'<geom name="floor" type="plane" size="6 6 0.1" {attrs}/>',
    ]
    index = 0
    for ix in range(-6, 7):
        for iy in range(-6, 7):
            if abs(ix) <= 1 and abs(iy) <= 1:
                continue
            height = float(rng.uniform(0.0, 0.03))
            if height < 0.004:
                continue
            x = ix * 0.25
            y = iy * 0.25
            geoms.append(
                f'<geom name="rough_{index}" type="box" pos="{x:.4f} {y:.4f} {height / 2:.4f}" '
                f'size="0.10 0.10 {height / 2:.4f}" {attrs}/>'
            )
            index += 1
    body = "\n    ".join(geoms)
    return f"""<mujoco model="macro_dog_rough">
  <include file="../robot.xml"/>
  {_OPTION}
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" directional="true"/>
    {body}
  </worldbody>
</mujoco>
"""


def slope_scene() -> str:
    """A 10 degree ramp about +y. The surface passes through the origin."""

    angle = np.deg2rad(10.0)
    half = angle / 2.0
    quat = f"{np.cos(half):.8f} 0 {np.sin(half):.8f} 0"
    attrs = _floor_attrs()
    return f"""<mujoco model="macro_dog_slope">
  <include file="../robot.xml"/>
  {_OPTION}
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" directional="true"/>
    <geom name="slope" type="plane" quat="{quat}" size="6 6 0.1" {attrs}/>
  </worldbody>
</mujoco>
"""


def steps_scene() -> str:
    """Steps of 2 cm, 10% of the 0.20 m shank."""

    attrs = _floor_attrs()
    geoms = [f'<geom name="floor" type="plane" size="6 6 0.1" {attrs}/>']
    for index, x in enumerate((0.40, 0.70, 1.00)):
        height = 0.02 * (index + 1)
        geoms.append(
            f'<geom name="step_{index}" type="box" pos="{x:.2f} 0 {height / 2:.4f}" '
            f'size="0.15 0.60 {height / 2:.4f}" {attrs}/>'
        )
    body = "\n    ".join(geoms)
    return f"""<mujoco model="macro_dog_steps">
  <include file="../robot.xml"/>
  {_OPTION}
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" directional="true"/>
    {body}
  </worldbody>
</mujoco>
"""


def scene_texts() -> dict[Path, str]:
    return {
        SCENE_XML: flat_scene(),
        SCENES_DIR / "scene_rough.xml": rough_scene(),
        SCENES_DIR / "scene_slope.xml": slope_scene(),
        SCENES_DIR / "scene_steps.xml": steps_scene(),
    }


def write_scenes(sim_root: Path | None = None) -> None:
    texts = scene_texts()
    if sim_root is not None:
        texts = {
            sim_root / path.relative_to(SCENE_XML.parent): text for path, text in texts.items()
        }
    for path, text in texts.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
