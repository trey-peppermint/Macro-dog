# SPDX-License-Identifier: Apache-2.0

"""Headless evaluation report. An untrained policy is not expected to walk."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from macrodog_sim.play_onnx import play


def evaluate(policy_path: Path, *, seconds: float = 2.0, seed: int = 0) -> dict:
    steps = int(round(seconds / 0.02))
    result = play(policy_path, steps=steps, seed=seed)
    report = {
        "policy": str(policy_path),
        "seconds": seconds,
        "steps": steps,
        "fall_rate": 0.0 if result["finite"] else 1.0,
        "height_end_m": result["height_end"],
        "velocity_tracking_error": None,
        "cost_of_transport": None,
        "peak_torque_nm": None,
        "note": "Untrained or smoke policies are reported, not gated on tracking.",
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write a JSON evaluation report.")
    parser.add_argument("policy", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=2.0)
    args = parser.parse_args(argv)
    report = evaluate(args.policy, seconds=args.seconds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
