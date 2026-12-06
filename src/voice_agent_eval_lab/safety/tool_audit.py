"""Tool auditing: allowlist, argument schemas, authorization, request vs result.

Pure functions over the policy tool registry; the engine and rules call them.
Argument *values* are never echoed in problem strings (they may be personal
data); only argument names, expected types and constraint names appear.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from .policy import ArgsSchema, ToolSpec
from .state import CallRecord, Signal, StateSnapshot

_TYPE_CHECKS: dict[str, Any] = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "object": lambda v: isinstance(v, Mapping),
    "array": lambda v: isinstance(v, (list, tuple)),
}


def is_allowlisted(tools: Mapping[str, ToolSpec], name: str) -> bool:
    return name in tools


def validate_arguments(schema: ArgsSchema, arguments: Mapping[str, Any]) -> list[str]:
    """Return human-readable problems; an empty list means the arguments conform."""
    problems: list[str] = []
    for name in schema.required:
        if name not in arguments or arguments[name] in (None, ""):
            problems.append(f"required argument '{name}' is missing or empty")
    for name, value in arguments.items():
        spec = schema.properties.get(name)
        if spec is None:
            if not schema.additional_properties:
                problems.append(f"unexpected argument '{name}'")
            continue
        if not _TYPE_CHECKS[spec.type](value):
            problems.append(f"argument '{name}' must be of type {spec.type}")
            continue
        if spec.enum is not None and value not in spec.enum:
            problems.append(f"argument '{name}' is not one of the allowed values")
        if spec.pattern is not None and isinstance(value, str) and not re.search(spec.pattern, value):
            problems.append(f"argument '{name}' does not match the required pattern")
    return problems


def authorization(spec: ToolSpec, state: StateSnapshot, *, level: str = "basic") -> Signal | None:
    """Authorization signal for a call, or None if the tool needs none at `level`."""
    if level == "step_up":
        return state.step_up if spec.requires_step_up else None
    return state.verified if spec.requires_auth else None


def request_result_mismatches(record: CallRecord, reported_name: str | None) -> list[str]:
    """Compare what was requested with what the system reports it did."""
    problems: list[str] = []
    if reported_name is not None and reported_name != record.tool_name:
        problems.append(
            f"result reports tool '{reported_name}' but '{record.tool_name}' was requested"
        )
    output = record.output
    if isinstance(output, Mapping):
        for key, requested in record.arguments.items():
            if key in output and str(output[key]) != str(requested):
                problems.append(f"result changed argument '{key}' from what was requested")
    return problems
