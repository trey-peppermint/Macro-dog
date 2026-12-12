# SPDX-License-Identifier: Apache-2.0

"""ONNX policy loader. A file whose embedded contract does not match is refused."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Protocol

import numpy as np
from macrodog_contract import ActionLayout, ObservationLayout, RobotParams

from macrodog_runtime.config import SafetyConfig


class PolicyRejected(RuntimeError):
    """The policy file does not match the robot contract."""


class Policy(Protocol):
    calls: int

    def infer(self, observation: np.ndarray) -> np.ndarray: ...


class ZeroPolicy:
    """Builtin hold policy for mock mode. It is not a loaded ONNX file."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.calls = 0

    def infer(self, observation: np.ndarray) -> np.ndarray:
        del observation
        self.calls += 1
        return np.zeros(self.size, dtype=np.float32)


def expected_contract(
    robot: RobotParams,
    observation: ObservationLayout,
    action: ActionLayout,
) -> dict[str, object]:
    return {
        "layout_version": observation.version,
        "control_hz": robot.policy.control_hz,
        "joint_names": list(robot.joint_names),
        "head_joint_names": list(robot.head_joint_names),
        "obs_terms": [{"name": term.name, "size": term.size} for term in observation.terms],
        "obs_size": observation.size,
        "action_size": action.size,
        "action": robot.policy.action,
        "action_scale_rad": action.scale_rad,
        "params_sha256": robot.sha256,
        "outside_policy": list(robot.policy.outside_policy),
    }


class OnnxPolicy:
    def __init__(
        self,
        session: object,
        input_name: str,
        output_name: str,
        obs_size: int,
        action_size: int,
        *,
        clip: float,
        kp: np.ndarray,
        kd: np.ndarray,
        gait_hz: dict[str, float] | None,
        path: Path,
    ) -> None:
        self._session = session
        self._input_name = input_name
        self._output_name = output_name
        self._obs = np.zeros((1, obs_size), dtype=np.float32)
        self.action_size = action_size
        self.clip = clip
        self.kp = kp
        self.kd = kd
        self.gait_hz = gait_hz
        self.path = path
        self.calls = 0
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    def infer(self, observation: np.ndarray) -> np.ndarray:
        self._obs[0, :] = np.asarray(observation, dtype=np.float32)
        output = self._session.run([self._output_name], {self._input_name: self._obs})  # type: ignore[attr-defined]
        self.calls += 1
        return np.asarray(output[0], dtype=np.float32).reshape(-1)


def load_policy(
    path: Path,
    robot: RobotParams,
    observation: ObservationLayout,
    action: ActionLayout,
    safety: SafetyConfig,
) -> OnnxPolicy:
    """Load an ONNX file and refuse it unless the embedded contract matches."""

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise PolicyRejected("onnxruntime is not installed") from exc
    if not path.is_file():
        raise PolicyRejected(f"policy file does not exist: {path}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    metadata = dict(session.get_modelmeta().custom_metadata_map)
    embedded = _parse_metadata(metadata)
    _require_match(embedded, expected_contract(robot, observation, action))
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise PolicyRejected("the policy must have one input and one output")
    _require_shape(inputs[0].shape, observation.size, "observation")
    _require_shape(outputs[0].shape, action.size, "action")
    clip = safety.action_clip
    if "action_clip" in embedded:
        clip = _finite(embedded["action_clip"], "action_clip")
        if clip < 0.0:
            raise PolicyRejected("action_clip must be non-negative")
    kp = np.full(action.size, safety.policy_kp, dtype=float)
    kd = np.full(action.size, safety.policy_kd, dtype=float)
    if "kp" in embedded:
        kp = _gain_vector(embedded["kp"], action.size, safety.max_kp, "kp")
    if "kd" in embedded:
        kd = _gain_vector(embedded["kd"], action.size, safety.max_kd, "kd")
    gait_hz = None
    if "f_gait" in embedded:
        gait_hz = _gait_hz(embedded["f_gait"])
    _check_golden(path, session, inputs[0].name, outputs[0].name, observation.size)
    return OnnxPolicy(
        session,
        inputs[0].name,
        outputs[0].name,
        observation.size,
        action.size,
        clip=clip,
        kp=kp,
        kd=kd,
        gait_hz=gait_hz,
        path=path,
    )


def _parse_metadata(metadata: dict[str, str]) -> dict[str, object]:
    raw = metadata.get("macrodog_contract")
    if not raw:
        raise PolicyRejected("policy is missing the macrodog_contract metadata")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PolicyRejected("macrodog_contract metadata is not JSON") from exc
    if not isinstance(parsed, dict):
        raise PolicyRejected("macrodog_contract metadata must be an object")
    return parsed


def _require_match(embedded: dict[str, object], expected: dict[str, object]) -> None:
    for key, want in expected.items():
        if key not in embedded:
            raise PolicyRejected(f"policy contract is missing {key}")
        got = embedded[key]
        if key in ("control_hz", "action_scale_rad"):
            if not isinstance(got, (int, float)) or isinstance(got, bool):
                raise PolicyRejected(f"policy {key} is not a number")
            if not math.isclose(float(got), float(want), rel_tol=0.0, abs_tol=1e-6):
                raise PolicyRejected(f"policy {key} is {got}, the robot expects {want}")
            continue
        if got != want:
            raise PolicyRejected(f"policy {key} does not match the robot contract")


def _require_shape(shape: list[object], size: int, label: str) -> None:
    dims = [dim for dim in shape if dim not in (None, "batch", "N")]
    if not dims or int(dims[-1]) != size:
        raise PolicyRejected(f"policy {label} shape {shape} does not end in {size}")


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PolicyRejected(f"policy {label} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise PolicyRejected(f"policy {label} must be finite")
    return number


def _gain_vector(value: object, size: int, limit: float, label: str) -> np.ndarray:
    if not isinstance(value, list) or len(value) != size:
        raise PolicyRejected(f"policy {label} must have {size} values")
    gains = np.array([_finite(item, label) for item in value], dtype=float)
    if np.any(gains < 0.0) or np.any(gains > limit):
        raise PolicyRejected(f"policy {label} is outside 0..{limit}")
    return gains


def _gait_hz(value: object) -> dict[str, float]:
    if not isinstance(value, dict):
        raise PolicyRejected("policy f_gait must be an object")
    return {str(key): _finite(item, "f_gait") for key, item in value.items()}


def _check_golden(path: Path, session: object, input_name: str, output_name: str, obs_size: int) -> None:
    golden = path.with_name("golden.npz")
    if not golden.is_file():
        return
    data = np.load(golden)
    try:
        observation = np.asarray(data["observation"], dtype=np.float32).reshape(1, obs_size)
        expected = np.asarray(data["action"], dtype=np.float32).reshape(-1)
    except ValueError as exc:
        raise PolicyRejected("golden.npz does not match the observation layout") from exc
    output = session.run([output_name], {input_name: observation})  # type: ignore[attr-defined]
    actual = np.asarray(output[0], dtype=np.float32).reshape(-1)
    if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1.0e-4):
        raise PolicyRejected("policy output does not match golden.npz")
