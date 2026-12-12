# SPDX-License-Identifier: Apache-2.0
"""Cross-cutting licence, asset, and clean-room checks.

Standard library only. Workstream packages that are not in the checkout are
skipped by the import smoke test rather than failed.
"""

from __future__ import annotations

import hashlib
import importlib
import re
import subprocess
import sys
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

SOURCE_SUFFIXES = {".py", ".pyi", ".sh", ".bash"}
MESH_SUFFIXES = {
    ".stl",
    ".step",
    ".stp",
    ".brep",
    ".3mf",
    ".obj",
    ".dae",
    ".glb",
    ".gltf",
    ".ply",
    ".off",
}
MODEL_SUFFIXES = {".onnx", ".npz", ".npy", ".pkl", ".pt", ".pth"}
BINARY_SUFFIXES = (
    MESH_SUFFIXES
    | MODEL_SUFFIXES
    | {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".pdf",
        ".zip",
        ".gz",
        ".tgz",
        ".wasm",
        ".so",
        ".dll",
        ".dylib",
        ".bin",
    }
)
MESH_PREFIX = "sim/model/generated/"
MODEL_PREFIX = "policies/"
ASSET_LICENSES = {"Apache-2.0", "CC0-1.0"}
ONNX_MAX_BYTES = 2 * 1024 * 1024
BINARY_MAX_BYTES = 8 * 1024 * 1024
HEADER_LINES = 8
EXCEPTIONS_FILE = "LICENCE-EXCEPTIONS.toml"
ASSETS_FILE = "ASSETS.toml"

# Banned everywhere, including as an exception entry. python-can is
# LGPL-3.0-only, pygame is LGPL, hypothesis is MPL-2.0, and reuse's
# licence expression includes GPL-3.0-or-later.
FORBIDDEN_PACKAGES = frozenset({"python-can", "pygame", "hypothesis", "reuse"})
KERNEL_PACKAGES = frozenset(
    {
        "build123d",
        "cadquery",
        "cadquery-ocp",
        "cadquery-ocp-novtk",
    }
)
WORKSPACE_PACKAGES = frozenset(
    {
        "macrodog-cad",
        "macrodog-contract",
        "macrodog-runtime",
        "macrodog-sim",
    }
)
ROBOT_ROOTS = frozenset({"runtime", "contract"})
SKIP_DIRS = frozenset({".git", ".venv", "venv", "build", "__pycache__", ".ruff_cache"})

SPDX_RE = re.compile(r"SPDX-License-Identifier:\s*([A-Za-z0-9][A-Za-z0-9.+-]*)")
GEOMETRY_IMPORT_RE = re.compile(
    r"\b(?:import_step|import_stl|import_brep|import_iges|import_dxf|"
    r"STEPControl_Reader|IGESControl_Reader|StlAPI_Reader)\b"
)
ROBOT_KERNEL_IMPORT_RE = re.compile(
    r"^\s*(?:import|from)\s+(?:build123d|OCP|cadquery|cadquery_ocp)\b",
    re.MULTILINE,
)
THIRD_PARTY_NAME_RE = re.compile(
    r"microduck|macroduck|pollen[-_]?robotics", re.IGNORECASE
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def noncommercial_needles() -> tuple[bytes, ...]:
    """Licence markers that must not appear in the tree.

    The marker is assembled here so this source does not contain the
    contiguous text it rejects.
    """
    suffix = bytes((78, 67))
    return (
        b"CC-BY-" + suffix,
        b"CC BY-" + suffix,
        b"CC-" + suffix,
        b"creativecommons.org/licenses/by-" + suffix.lower(),
    )


def _suffix(path: Path) -> str:
    return path.suffix.lower()


def _rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def iter_files(root: Path) -> list[Path]:
    """Tracked files when this is a git checkout, otherwise a filesystem walk."""
    if (root / ".git").exists():
        proc = subprocess.run(
            ["git", "ls-files", "-z", "-c", "-o", "--exclude-standard"],
            cwd=root,
            check=True,
            capture_output=True,
        )
        rels = [item.decode() for item in proc.stdout.split(b"\0") if item]
        return [root / rel for rel in rels]
    found: list[Path] = []
    for dirpath, dirnames, filenames in root.walk():
        dirnames[:] = [name for name in dirnames if name not in SKIP_DIRS]
        for name in filenames:
            found.append(dirpath / name)
    return found


def _selected(root: Path, files: Iterable[Path] | None) -> list[Path]:
    return list(files) if files is not None else iter_files(root)


def check_headers(root: Path, files: Iterable[Path] | None = None) -> list[str]:
    failures: list[str] = []
    for path in _selected(root, files):
        if _suffix(path) not in SOURCE_SUFFIXES or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
        window = text.splitlines()[:HEADER_LINES]
        found = [match.group(1) for line in window if (match := SPDX_RE.search(line))]
        rel = _rel(root, path)
        if not found:
            failures.append(f"{rel}: missing SPDX-License-Identifier: Apache-2.0")
        elif found[0] != "Apache-2.0":
            failures.append(
                f"{rel}: SPDX identifier is {found[0]}, expected Apache-2.0"
            )
    return failures


@dataclass(frozen=True)
class Asset:
    path: str
    origin: str
    license: str
    sha256: str


def load_assets(root: Path) -> list[Asset]:
    manifest = root / ASSETS_FILE
    if not manifest.is_file():
        return []
    data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    rows = data.get("asset", [])
    if isinstance(rows, dict):
        raise ValueError(f"{ASSETS_FILE} must use [[asset]] entries")
    assets: list[Asset] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{ASSETS_FILE} asset {index} is not a table")
        missing = {"path", "origin", "license", "sha256"} - row.keys()
        if missing:
            raise ValueError(
                f"{ASSETS_FILE} asset {index} missing {', '.join(sorted(missing))}"
            )
        assets.append(
            Asset(
                path=str(row["path"]),
                origin=str(row["origin"]),
                license=str(row["license"]),
                sha256=str(row["sha256"]),
            )
        )
    return assets


def _binary_cap(rel: str) -> int:
    if rel.lower().endswith(".onnx"):
        return ONNX_MAX_BYTES
    return BINARY_MAX_BYTES


def check_assets(root: Path, files: Iterable[Path] | None = None) -> list[str]:
    """Every committed binary is listed, hashed, and permissively licensed.

    Meshes are allowed only under ``sim/model/generated/``. Model files are
    allowed only under ``policies/``. A missing manifest is valid when the
    tree has no binary assets.
    """
    failures: list[str] = []
    try:
        assets = load_assets(root)
    except (ValueError, tomllib.TOMLDecodeError) as exc:
        return [str(exc)]

    by_path: dict[str, Asset] = {}
    for asset in assets:
        if asset.path in by_path:
            failures.append(f"{ASSETS_FILE}: duplicate path {asset.path}")
            continue
        by_path[asset.path] = asset
        rel = asset.path
        location = _asset_location_error(rel)
        if location:
            failures.append(location)
        if asset.license not in ASSET_LICENSES:
            failures.append(
                f"{rel}: licence {asset.license} is not Apache-2.0 or CC0-1.0"
            )
        if not asset.origin.strip():
            failures.append(f"{rel}: origin is empty")
        elif THIRD_PARTY_NAME_RE.search(asset.origin):
            failures.append(f"{rel}: origin names a third-party robot asset")
        if _suffix(Path(rel)) in MESH_SUFFIXES and "cad" not in asset.origin.lower():
            failures.append(f"{rel}: mesh origin must name the in-repo CAD export")
        if not re.fullmatch(r"[0-9a-f]{64}", asset.sha256.strip().lower()):
            failures.append(f"{rel}: sha256 must be 64 hex characters")
        file_path = root / rel
        if not file_path.is_file():
            failures.append(f"{rel}: listed in {ASSETS_FILE} but missing from the tree")
            continue
        payload = file_path.read_bytes()
        digest = sha256_bytes(payload)
        if digest != asset.sha256.strip().lower():
            failures.append(f"{rel}: sha256 is {digest}, manifest says {asset.sha256}")
        cap = _binary_cap(rel)
        if len(payload) > cap:
            failures.append(f"{rel}: {len(payload)} bytes exceeds the {cap} byte cap")

    for path in _selected(root, files):
        if not path.is_file() or _suffix(path) not in BINARY_SUFFIXES:
            continue
        rel = _rel(root, path)
        if rel == ASSETS_FILE:
            continue
        if rel not in by_path:
            failures.append(f"{rel}: binary asset is not listed in {ASSETS_FILE}")
        location = _asset_location_error(rel)
        if location and rel not in by_path:
            failures.append(location)
    return failures


def _asset_location_error(rel: str) -> str | None:
    suffix = _suffix(Path(rel))
    if suffix in MESH_SUFFIXES and not rel.startswith(MESH_PREFIX):
        return f"{rel}: meshes are committed only under {MESH_PREFIX}"
    if suffix in MODEL_SUFFIXES and not rel.startswith(MODEL_PREFIX):
        return f"{rel}: model files are committed only under {MODEL_PREFIX}"
    return None


def check_clean_room(root: Path, files: Iterable[Path] | None = None) -> list[str]:
    failures: list[str] = []
    needles = noncommercial_needles()
    for path in _selected(root, files):
        if not path.is_file():
            continue
        rel = _rel(root, path)
        if THIRD_PARTY_NAME_RE.search(path.name):
            failures.append(f"{rel}: filename matches a third-party robot asset name")
        payload = path.read_bytes()
        if _grants_noncommercial_licence(payload, needles):
            failures.append(f"{rel}: contains a non-commercial licence marker")
        if rel.startswith("cad/") and _suffix(path) == ".py":
            text = payload.decode("utf-8", errors="replace")
            if GEOMETRY_IMPORT_RE.search(text):
                failures.append(f"{rel}: imports geometry instead of building it")
        if _is_robot_source(rel) and _suffix(path) == ".py":
            text = payload.decode("utf-8", errors="replace")
            if ROBOT_KERNEL_IMPORT_RE.search(text):
                failures.append(
                    f"{rel}: the CAD kernel is build-time only and is not imported here"
                )
    return failures


def _grants_noncommercial_licence(payload: bytes, needles: tuple[bytes, ...]) -> bool:
    """True when a marker is a grant rather than a sentence that forbids it.

    The foundation README names the non-commercial mesh licence in order to
    reject it. That sentence is not a licence grant. A marker on any other
    line is.
    """
    for line in payload.splitlines():
        if not any(needle in line for needle in needles):
            continue
        lowered = line.lower()
        if (
            b"not used" in lowered
            or b"not belong" in lowered
            or b"no cc" in lowered
            or b"must not" in lowered
        ):
            continue
        return True
    return False


def _is_robot_source(rel: str) -> bool:
    top = rel.split("/", 1)[0]
    return top in ROBOT_ROOTS


def normalize_package(spec: str) -> str:
    token = spec.strip()
    if not token:
        return ""
    token = re.split(r"[\s<>=!~;@\[]", token, maxsplit=1)[0]
    return token.lower().replace("_", "-")


def declared_specs(text: str) -> list[str]:
    """Dependency requirement strings from a pyproject file."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return []
    specs: list[str] = []
    project = data.get("project") or {}
    specs.extend(_string_list(project.get("dependencies")))
    optional = project.get("optional-dependencies") or {}
    if isinstance(optional, dict):
        for group in optional.values():
            specs.extend(_string_list(group))
    groups = data.get("dependency-groups") or {}
    if isinstance(groups, dict):
        for group in groups.values():
            specs.extend(_string_list(group))
    return specs


def project_dependencies(text: str) -> list[str]:
    """Runtime requirement strings only, excluding optional and dev groups."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return []
    project = data.get("project") or {}
    return _string_list(project.get("dependencies"))


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


@dataclass(frozen=True)
class ExceptionEntry:
    id: str
    name: str
    spdx: str
    scope: str
    ships_on_robot: bool
    copied_into_repo: bool
    packages: frozenset[str]
    reason: str


def load_exceptions(root: Path) -> list[ExceptionEntry]:
    path = root / EXCEPTIONS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"missing {EXCEPTIONS_FILE}")
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    rows = data.get("exception", [])
    if not isinstance(rows, list):
        raise ValueError(f"{EXCEPTIONS_FILE} must use [[exception]] entries")
    entries: list[ExceptionEntry] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{EXCEPTIONS_FILE} entry {index} is not a table")
        required = {
            "id",
            "name",
            "spdx",
            "scope",
            "ships_on_robot",
            "copied_into_repo",
            "packages",
            "reason",
        }
        missing = required - row.keys()
        if missing:
            raise ValueError(
                f"{EXCEPTIONS_FILE} entry {index} missing {', '.join(sorted(missing))}"
            )
        packages = row["packages"]
        if not isinstance(packages, list) or not all(
            isinstance(item, str) for item in packages
        ):
            raise ValueError(
                f"{EXCEPTIONS_FILE} entry {index} packages must be strings"
            )
        entries.append(
            ExceptionEntry(
                id=str(row["id"]),
                name=str(row["name"]),
                spdx=str(row["spdx"]),
                scope=str(row["scope"]),
                ships_on_robot=bool(row["ships_on_robot"]),
                copied_into_repo=bool(row["copied_into_repo"]),
                packages=frozenset(normalize_package(item) for item in packages),
                reason=str(row["reason"]),
            )
        )
    return entries


def exception_packages(root: Path) -> frozenset[str]:
    try:
        entries = load_exceptions(root)
    except (FileNotFoundError, ValueError, tomllib.TOMLDecodeError):
        return frozenset()
    packages: set[str] = set()
    for entry in entries:
        packages.update(entry.packages)
    return frozenset(packages)


def check_exceptions(root: Path) -> list[str]:
    try:
        entries = load_exceptions(root)
    except (FileNotFoundError, ValueError, tomllib.TOMLDecodeError) as exc:
        return [str(exc)]
    failures: list[str] = []
    if not entries:
        failures.append(f"{EXCEPTIONS_FILE} lists no exceptions")
    seen: set[str] = set()
    for entry in entries:
        if entry.id in seen:
            failures.append(f"{EXCEPTIONS_FILE}: duplicate id {entry.id}")
        seen.add(entry.id)
        if entry.scope != "build-time":
            failures.append(f"{entry.id}: scope must be build-time")
        if entry.ships_on_robot:
            failures.append(f"{entry.id}: ships_on_robot must be false")
        if entry.copied_into_repo:
            failures.append(f"{entry.id}: copied_into_repo must be false")
        if "LGPL" not in entry.spdx:
            failures.append(f"{entry.id}: spdx must name the weak-copyleft licence")
        if not entry.packages:
            failures.append(f"{entry.id}: packages is empty")
        banned = entry.packages & FORBIDDEN_PACKAGES
        if banned:
            failures.append(
                f"{entry.id}: cannot except banned packages {', '.join(sorted(banned))}"
            )
        if not entry.reason.strip():
            failures.append(f"{entry.id}: reason is empty")
    return failures


def member_role(rel: str) -> str:
    """Classify a pyproject path as robot, sim, cad, root, or other."""
    rel = rel.strip().replace("\\", "/")
    while rel.startswith("./"):
        rel = rel[2:]
    if rel in {"", ".", "pyproject.toml"}:
        return "root"
    top = rel.split("/", 1)[0]
    if top in ROBOT_ROOTS:
        return "robot"
    if top in {"sim", "cad"}:
        return top
    return "other"


def check_dependencies(root: Path, files: Iterable[Path] | None = None) -> list[str]:
    """Reject banned packages, and keep the CAD kernel off the robot."""
    failures: list[str] = []
    allowed = exception_packages(root)
    selected = _selected(root, files)
    for path in selected:
        if not path.is_file():
            continue
        rel = _rel(root, path)
        name = path.name
        if name == "pyproject.toml":
            failures.extend(
                _check_pyproject(rel, path.read_text(encoding="utf-8"), allowed)
            )
        elif name == "uv.lock":
            failures.extend(_check_lock(rel, path.read_text(encoding="utf-8"), allowed))
        elif name.startswith("requirements") and _suffix(path) == ".txt":
            failures.extend(
                _check_requirement_text(rel, path.read_text(encoding="utf-8"), allowed)
            )
    return failures


def _check_requirement_text(rel: str, text: str, allowed: frozenset[str]) -> list[str]:
    failures: list[str] = []
    role = member_role(rel)
    for line in text.splitlines():
        stripped = line.split("#", 1)[0].strip()
        if not stripped or stripped.startswith("-"):
            continue
        package = normalize_package(stripped)
        if package in WORKSPACE_PACKAGES:
            continue
        failures.extend(_judge_package(rel, package, role, allowed))
    return failures


def _check_pyproject(rel: str, text: str, allowed: frozenset[str]) -> list[str]:
    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        return [f"{rel}: {exc}"]
    failures: list[str] = []
    role = member_role(rel)
    for spec in declared_specs(text):
        package = normalize_package(spec)
        if not package or package in WORKSPACE_PACKAGES:
            continue
        failures.extend(_judge_package(rel, package, role, allowed))
    return failures


def _judge_package(
    rel: str, package: str, role: str, allowed: frozenset[str]
) -> list[str]:
    if package in FORBIDDEN_PACKAGES:
        return [f"{rel}: declares banned package {package}"]
    if package not in allowed and package not in KERNEL_PACKAGES:
        return []
    if role == "cad" and package in allowed:
        return []
    if role == "cad":
        return [f"{rel}: {package} is not listed in {EXCEPTIONS_FILE}"]
    return [f"{rel}: {package} is a build-time CAD dependency and is not declared here"]


def _check_lock(rel: str, text: str, allowed: frozenset[str]) -> list[str]:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        return [f"{rel}: {exc}"]
    failures: list[str] = []
    packages = data.get("package", [])
    if not isinstance(packages, list):
        return failures
    graph: dict[str, set[str]] = {}
    roles: dict[str, str] = {}
    for pkg in packages:
        if not isinstance(pkg, dict) or "name" not in pkg:
            continue
        name = normalize_package(str(pkg["name"]))
        deps: set[str] = set()
        raw = pkg.get("dependencies") or []
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict) and "name" in item:
                    deps.add(normalize_package(str(item["name"])))
                elif isinstance(item, str):
                    deps.add(normalize_package(item))
        elif isinstance(raw, dict):
            deps.update(normalize_package(key) for key in raw)
        graph[name] = deps
        if name in FORBIDDEN_PACKAGES:
            failures.append(f"{rel}: locks banned package {name}")
        source = pkg.get("source") if isinstance(pkg.get("source"), dict) else {}
        local = ""
        for key in ("editable", "directory", "path", "virtual"):
            value = source.get(key)
            if isinstance(value, str):
                local = value
                break
        if local:
            roles[name] = member_role(local)
    for name, role in roles.items():
        if role not in {"robot", "sim", "cad"}:
            continue
        closure = _closure(graph, name)
        for dep in sorted(closure):
            if dep in FORBIDDEN_PACKAGES:
                failures.append(f"{rel}: {name} depends on banned package {dep}")
            if dep in allowed or dep in KERNEL_PACKAGES:
                if not (role == "cad" and dep in allowed):
                    failures.append(
                        f"{rel}: {name} depends on build-time package {dep}"
                    )
    return failures


def _closure(graph: dict[str, set[str]], root: str) -> set[str]:
    seen: set[str] = set()
    stack = list(graph.get(root, ()))
    while stack:
        name = stack.pop()
        if name in seen or name == root:
            continue
        seen.add(name)
        stack.extend(graph.get(name, ()))
    return seen


class ImportStatus(Enum):
    IMPORTED = "imported"
    ABSENT = "absent"
    MISSING_DEPENDENCY = "missing-dependency"


@dataclass(frozen=True)
class Workstream:
    name: str
    directories: tuple[str, ...]


WORKSTREAMS = (
    Workstream(
        "contract",
        ("contract/src/macrodog_contract", "contract/macrodog_contract"),
    ),
    Workstream(
        "runtime",
        ("runtime/src/macrodog_runtime", "runtime/macrodog_runtime"),
    ),
    Workstream("sim", ("sim/src/macrodog_sim", "sim/macrodog_sim")),
    Workstream("cad", ("cad/macrodog_cad", "cad/src/macrodog_cad")),
)


def find_workstream(root: Path, workstream: Workstream) -> tuple[Path, str] | None:
    for relative in workstream.directories:
        path = root / relative
        if path.is_dir():
            return path.parent, path.name
    return None


def import_workstream(root: Path, workstream: Workstream) -> ImportStatus:
    """Import a workstream package if its source tree is in this checkout.

    A missing package or a missing third-party dependency is reported. A
    syntax or runtime error propagates so a broken package fails the smoke test.
    """
    found = find_workstream(root, workstream)
    if found is None:
        return ImportStatus.ABSENT
    parent, module = found
    sys.path.insert(0, str(parent))
    imported_before = {
        key for key in sys.modules if key == module or key.startswith(module + ".")
    }
    try:
        importlib.import_module(module)
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if missing == module:
            return ImportStatus.ABSENT
        if missing.startswith(module + "."):
            raise
        return ImportStatus.MISSING_DEPENDENCY
    finally:
        if sys.path and sys.path[0] == str(parent):
            sys.path.pop(0)
        for key in list(sys.modules):
            if key in imported_before:
                continue
            if key == module or key.startswith(module + "."):
                del sys.modules[key]
    return ImportStatus.IMPORTED
