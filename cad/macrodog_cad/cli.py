# SPDX-License-Identifier: Apache-2.0
"""``macrodog-cad`` command line."""

from __future__ import annotations

import argparse
from pathlib import Path

from macrodog_cad.checks import problems
from macrodog_cad.kernel import export_solid
from macrodog_cad.manifest import manifest_json
from macrodog_cad.model import build_robot


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _model():
    return build_robot()


def _cmd_check(_args: argparse.Namespace) -> int:
    model = _model()
    found = problems(model)
    _print_mass(model)
    if found:
        for item in found:
            print(f"fail: {item}")
        return 1
    print("check: ok")
    return 0


def _cmd_sim_export(args: argparse.Namespace) -> int:
    model = _model()
    out = Path(args.out) if args.out else _repo_root() / "cad" / "export"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "robot_model.json"
    path.write_text(manifest_json(model), encoding="utf-8")
    print(path)
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    model = _model()
    selected = [part for part in model.parts if part.name == args.part or args.part == "all"]
    if not selected:
        print(f"unknown part {args.part}")
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kinds = [item.strip() for item in args.format.split(",") if item.strip()]
    for part in selected:
        for kind in kinds:
            suffix = "stl" if kind == "stl" else "step"
            unit = args.unit if kind == "stl" else "mm"
            name = part.name if unit == "mm" else f"{part.name}_m"
            export_solid(part.solid, str(out / f"{name}.{suffix}"), kind, unit=unit)
            print(out / f"{name}.{suffix}")
    return 0


def _print_mass(model) -> None:
    print(f"mass_kg {model.mass_kg:.3f}  cap {model.params.mass_cap_kg:.3f}")
    print(f"shell_kg {model.shell_mass_kg:.3f}")
    for link in model.links:
        shell = sum(part.mass_kg for part in link.parts if part.cosmetic)
        print(f"  {link.name:16} {link.mass_kg:7.3f}  shell {shell:6.3f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="macrodog-cad")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="mass, inertia, and printer-bed checks")
    check.set_defaults(func=_cmd_check)

    export = sub.add_parser("export", help="write STL and/or STEP for one part, or all")
    export.add_argument("part")
    export.add_argument("--format", default="stl,step")
    export.add_argument("--out", required=True)
    export.add_argument("--unit", choices=("mm", "m"), default="mm")
    export.set_defaults(func=_cmd_export)

    sim = sub.add_parser("sim-export", help="write cad/export/robot_model.json")
    sim.add_argument("--out", default="")
    sim.set_defaults(func=_cmd_sim_export)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
