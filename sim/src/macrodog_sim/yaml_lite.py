# SPDX-License-Identifier: Apache-2.0

"""Indent YAML subset for the sim data files.

Supports maps, nested maps, comments, numbers, bare strings, and one-line
lists. It is not a general YAML parser.
"""

from __future__ import annotations

from typing import Any


def loads(text: str) -> dict[str, Any]:
    lines: list[tuple[int, str]] = []
    for raw in text.splitlines():
        stripped = raw.split("#", 1)[0].rstrip()
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        lines.append((indent, stripped.strip()))
    value, index = _read_map(lines, 0, lines[0][0] if lines else 0)
    if index != len(lines):
        raise ValueError("yaml_lite did not consume the whole document")
    if not isinstance(value, dict):
        raise ValueError("yaml_lite expected a mapping at the root")
    return value


def _read_map(
    lines: list[tuple[int, str]],
    index: int,
    indent: int,
) -> tuple[dict[str, Any], int]:
    mapping: dict[str, Any] = {}
    while index < len(lines):
        level, text = lines[index]
        if level < indent:
            break
        if level > indent:
            raise ValueError(f"unexpected indent before {text!r}")
        if ":" not in text:
            raise ValueError(f"expected key: value, got {text!r}")
        key, rest = text.split(":", 1)
        key = key.strip()
        rest = rest.strip()
        index += 1
        if rest:
            mapping[key] = _scalar(rest)
            continue
        if index >= len(lines) or lines[index][0] <= level:
            mapping[key] = {}
            continue
        child_indent = lines[index][0]
        mapping[key], index = _read_map(lines, index, child_indent)
    return mapping, index


def _scalar(text: str) -> Any:
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_scalar(part.strip()) for part in inner.split(",")]
    try:
        if text.lower() in {"true", "false"}:
            return text.lower() == "true"
        if any(character in text for character in ".eE"):
            return float(text)
        return int(text)
    except ValueError:
        return text
