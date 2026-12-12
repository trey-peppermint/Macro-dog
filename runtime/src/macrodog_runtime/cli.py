# SPDX-License-Identifier: Apache-2.0

"""``macrodog`` command line."""

from __future__ import annotations

import argparse
from pathlib import Path

from macrodog_runtime.app import ControlApp
from macrodog_runtime.control.state_machine import State
from macrodog_runtime.loop import Loop
from macrodog_runtime.tools.bus_scan import scan
from macrodog_runtime.tools.calibrate import calibrate
from macrodog_runtime.tools.doctor import doctor_ok, run_doctor
from macrodog_runtime.tools.jitter_bench import evaluate_jitter
from macrodog_runtime.tools.replay import replay


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="macrodog")
    parser.add_argument("--config", type=Path, default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="boot and run the control loop")
    run.add_argument("--mode", choices=("hw", "mock", "sim"), default=None)
    run.add_argument("--ticks", type=int, default=None)
    run.add_argument("--policy", type=Path, default=None)
    run.add_argument("--model", type=Path, default=None)
    run.set_defaults(func=_run)

    doctor = sub.add_parser("doctor", help="check the contract and the wiring files")
    doctor.add_argument("--mode", choices=("hw", "mock", "sim"), default="mock")
    doctor.set_defaults(func=_doctor)

    buses = sub.add_parser("bus-scan", help="list actuator ids without enabling torque")
    buses.add_argument("--mode", choices=("hw", "mock", "sim"), default="mock")
    buses.set_defaults(func=_scan)

    cal = sub.add_parser("calibrate", help="low-gain sign check, then torque off")
    cal.add_argument("--mode", choices=("hw", "mock", "sim"), default="mock")
    cal.set_defaults(func=_calibrate)

    bench = sub.add_parser("jitter-bench", help="measure loop period error")
    bench.add_argument("--mode", choices=("hw", "mock", "sim"), default="mock")
    bench.add_argument("--ticks", type=int, default=100)
    bench.set_defaults(func=_bench)

    log = sub.add_parser("replay", help="check a recorded tick log")
    log.add_argument("path", type=Path)
    log.set_defaults(func=_replay)

    args = parser.parse_args(argv)
    return int(args.func(args))


def _run(args: argparse.Namespace) -> int:
    app = _app(args)
    state = app.boot()
    try:
        Loop(app, app.clock, app.period_s).run(args.ticks)
    finally:
        app.close()
    return 0 if state is State.IDLE else 1


def _doctor(args: argparse.Namespace) -> int:
    app = _app(args)
    checks = run_doctor(app)
    for item in checks:
        mark = "ok" if item.ok else "FAIL"
        print(f"{mark:4} {item.name}: {item.detail}")
    app.close()
    return 0 if doctor_ok(checks) else 1


def _scan(args: argparse.Namespace) -> int:
    app = _app(args)
    found = scan(app)
    for name in sorted(found):
        print(f"{name}: {', '.join(str(item) for item in found[name])}")
    enabled = app.last_command.enabled
    app.close()
    return 1 if enabled else 0


def _calibrate(args: argparse.Namespace) -> int:
    app = _app(args)
    try:
        state = calibrate(app)
    finally:
        app.close()
    print(state.value)
    return 0 if state is State.IDLE else 1


def _bench(args: argparse.Namespace) -> int:
    app = _app(args)
    app.boot()
    loop = Loop(app, app.clock, app.period_s)
    try:
        loop.run(args.ticks)
    finally:
        app.close()
    report = evaluate_jitter(loop.errors)
    print(
        f"p99={report.p99_s:.6f}s p99.9={report.p999_s:.6f}s max={report.max_s:.6f}s "
        f"{'pass' if report.passed else 'fail'}"
    )
    return 0 if report.passed else 1


def _replay(args: argparse.Namespace) -> int:
    app = _app(args)
    problems = replay(args.path, app.robot, app.observation_layout)
    app.close()
    for problem in problems:
        print(problem)
    return 0 if not problems else 1


def _app(args: argparse.Namespace) -> ControlApp:
    mode = getattr(args, "mode", None)
    policy = getattr(args, "policy", None)
    model = getattr(args, "model", None)
    return ControlApp(
        config_dir=args.config,
        mode=mode,
        policy_path=policy,
        model_path=model,
    )
