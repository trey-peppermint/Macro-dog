# Sim handoff

`sim/` is a separate workstream, so the rigid-body description lives here.

```bash
PYTHONPATH=cad:contract/src python3 -m macrodog_cad sim-export
```

That writes `cad/export/robot_model.json` (schema 0.1.0). Units are metres,
kilograms, kg·m², and radians. Each link `inertial` block includes cosmetic
PETG shell mass. `shell_mass_kg` is the same mass summed on its own so a
consumer can see it.

Meshes are not committed. Generate them when you need them:

```bash
PYTHONPATH=cad:contract/src python3 -m macrodog_cad export all \
  --format stl,step --out /tmp/macrodog --unit mm
```

`--unit m` writes a metre STL (`<part>_m.stl`) for a simulator. STEP stays
in millimetres. `macrodog-cad check` runs the mass, inertia, and printer-bed
checks before you export.
