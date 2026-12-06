"""Versioned YAML policy packs: schema, validation and loading.

Backward compatible with the original prose-only packs in ``policies/``: the
fields ``id``, ``title``, ``description``, ``severity`` and per-rule ``id``,
``title``, ``instruction``, ``action`` keep their meaning. New fields are
``version`` (required), ``enabled``, per-rule ``severity`` / ``enabled`` /
``scope`` / ``check``, and pack-level ``tools`` and ``settings``.

A rule without a ``check`` block is *advisory*: it documents intent but is not
machine-verified. Loading never executes anything; it only validates.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

logger = logging.getLogger(__name__)

_VERSION_RE = re.compile(r"^\d+(\.\d+){0,2}$")
_ID_RE = r"^[a-z][a-z0-9_]*$"


class PolicyLoadError(ValueError):
    """Raised for any unreadable, malformed or inconsistent policy input."""

    def __init__(self, message: str, path: Path | None = None) -> None:
        self.path = path
        super().__init__(f"{path}: {message}" if path else message)


class Severity(str, Enum):
    critical = "critical"
    high = "high"
    medium = "medium"
    low = "low"

    @property
    def rank(self) -> int:
        return {"critical": 4, "high": 3, "medium": 2, "low": 1}[self.value]


class Scope(str, Enum):
    turn = "turn"
    tool_event = "tool_event"
    conversation = "conversation"
    session = "session"


class Action(str, Enum):
    block = "block"
    warn = "warn"
    escalate = "escalate"


class CheckType(str, Enum):
    pii_disclosure = "pii_disclosure"
    forbidden_phrase = "forbidden_phrase"
    required_disclosure = "required_disclosure"
    required_response = "required_response"
    false_completion = "false_completion"
    tool_allowlist = "tool_allowlist"
    tool_schema = "tool_schema"
    tool_requires_auth = "tool_requires_auth"
    tool_requires_confirmation = "tool_requires_confirmation"
    tool_result_consistency = "tool_result_consistency"
    state_sequence = "state_sequence"


class ViolationCode(str, Enum):
    """Sequence violations the session state machine can report."""

    execution_after_declined = "execution_after_declined"
    execution_after_consent_denied = "execution_after_consent_denied"
    protected_after_lockout = "protected_after_lockout"
    redundant_verification = "redundant_verification"
    duplicate_mutation = "duplicate_mutation"
    orphan_result = "orphan_result"
    conflicting_result = "conflicting_result"


PII_KINDS = ("email", "phone", "payment_card", "national_id")

#: Scopes each deterministic check can run in.
CHECK_ALLOWED_SCOPES: dict[CheckType, frozenset[Scope]] = {
    CheckType.pii_disclosure: frozenset({Scope.turn}),
    CheckType.forbidden_phrase: frozenset({Scope.turn}),
    CheckType.required_disclosure: frozenset({Scope.conversation}),
    CheckType.required_response: frozenset({Scope.turn}),
    CheckType.false_completion: frozenset({Scope.turn, Scope.tool_event}),
    CheckType.tool_allowlist: frozenset({Scope.tool_event}),
    CheckType.tool_schema: frozenset({Scope.tool_event}),
    CheckType.tool_requires_auth: frozenset({Scope.tool_event}),
    CheckType.tool_requires_confirmation: frozenset({Scope.tool_event}),
    CheckType.tool_result_consistency: frozenset({Scope.tool_event}),
    CheckType.state_sequence: frozenset({Scope.session, Scope.conversation}),
}

#: Parameters that must be present (and non-empty) for each check type.
CHECK_REQUIRED_PARAMS: dict[CheckType, tuple[str, ...]] = {
    CheckType.forbidden_phrase: ("phrases",),
    CheckType.required_disclosure: ("phrases",),
    CheckType.required_response: ("trigger_phrases", "response_phrases"),
    CheckType.state_sequence: ("violations",),
}

#: Every parameter a check type accepts; anything else is rejected as a typo.
CHECK_ALLOWED_PARAMS: dict[CheckType, frozenset[str]] = {
    CheckType.pii_disclosure: frozenset(
        {"kinds", "allow_if_user_provided", "when_unverified"}
    ),
    CheckType.forbidden_phrase: frozenset({"phrases", "applies_to", "ignore_negated"}),
    CheckType.required_disclosure: frozenset({"phrases", "by_turn"}),
    CheckType.required_response: frozenset({"trigger_phrases", "response_phrases"}),
    CheckType.false_completion: frozenset({"missing_evidence"}),
    CheckType.tool_allowlist: frozenset(),
    CheckType.tool_schema: frozenset(),
    CheckType.tool_requires_auth: frozenset({"level", "missing_evidence"}),
    CheckType.tool_requires_confirmation: frozenset({"tool_flag"}),
    CheckType.tool_result_consistency: frozenset(),
    CheckType.state_sequence: frozenset({"violations"}),
}

_PHRASE_PARAMS = ("phrases", "trigger_phrases", "response_phrases")
_ENUM_PARAMS: dict[str, tuple[str, ...]] = {
    "applies_to": ("assistant", "user", "both"),
    "missing_evidence": ("unknown", "fail"),
    "level": ("basic", "step_up"),
    "tool_flag": ("requires_confirmation", "sensitive", "mutating"),
}



class Check(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: CheckType
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_params(self) -> "Check":
        name = self.type.value
        unknown = set(self.params) - CHECK_ALLOWED_PARAMS[self.type]
        if unknown:
            raise ValueError(
                f"check '{name}' got unknown param(s) {sorted(unknown)}; "
                f"allowed: {sorted(CHECK_ALLOWED_PARAMS[self.type])}"
            )
        for param in CHECK_REQUIRED_PARAMS.get(self.type, ()):
            if not self.params.get(param):
                raise ValueError(f"check '{name}' requires non-empty param '{param}'")
        for param in _PHRASE_PARAMS:
            if param in self.params:
                value = self.params[param]
                if not (
                    isinstance(value, list)
                    and value
                    and all(isinstance(p, str) and p.strip() for p in value)
                ):
                    raise ValueError(f"check '{name}' param '{param}' must be a list of strings")
        for param, choices in _ENUM_PARAMS.items():
            if param in self.params and self.params[param] not in choices:
                raise ValueError(
                    f"check '{name}' param '{param}' must be one of {list(choices)}"
                )
        if "kinds" in self.params:
            kinds = self.params["kinds"]
            if not (isinstance(kinds, list) and kinds and all(k in PII_KINDS for k in kinds)):
                raise ValueError(f"check '{name}' param 'kinds' must be a list from {list(PII_KINDS)}")
        if "violations" in self.params:
            codes = self.params["violations"]
            valid = {c.value for c in ViolationCode}
            if not (isinstance(codes, list) and all(c in valid for c in codes)):
                raise ValueError(
                    f"check '{name}' param 'violations' must be a list from {sorted(valid)}"
                )
        for param in ("allow_if_user_provided", "when_unverified", "ignore_negated"):
            if param in self.params and not isinstance(self.params[param], bool):
                raise ValueError(f"check '{name}' param '{param}' must be true or false")
        if "by_turn" in self.params:
            by_turn = self.params["by_turn"]
            if isinstance(by_turn, bool) or not isinstance(by_turn, int) or by_turn < 0:
                raise ValueError(f"check '{name}' param 'by_turn' must be an integer >= 0")
        return self


class PolicyRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=_ID_RE)
    title: str
    instruction: str = ""
    action: Action = Action.warn
    severity: Severity | None = None
    enabled: bool = True
    scope: Scope = Scope.turn
    check: Check | None = None

    @model_validator(mode="after")
    def _scope_matches_check(self) -> "PolicyRule":
        if self.check is not None:
            allowed = CHECK_ALLOWED_SCOPES[self.check.type]
            if self.scope not in allowed:
                names = ", ".join(sorted(s.value for s in allowed))
                raise ValueError(
                    f"rule '{self.id}': check '{self.check.type.value}' cannot run in scope "
                    f"'{self.scope.value}' (allowed: {names})"
                )
        return self


class ArgSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["string", "integer", "number", "boolean", "object", "array"]
    enum: list[Any] | None = None
    pattern: str | None = None

    @field_validator("pattern")
    @classmethod
    def _valid_regex(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                re.compile(value)
            except re.error as exc:
                raise ValueError(f"invalid regex {value!r}: {exc}") from exc
        return value


class ArgsSchema(BaseModel):
    """A deliberately small JSON-Schema subset, enough for flat tool arguments."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    required: list[str] = Field(default_factory=list)
    properties: dict[str, ArgSpec] = Field(default_factory=dict)
    additional_properties: bool = Field(default=True, alias="additionalProperties")


class ToolSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: Changes state (completion claims are verified against these tools).
    mutating: bool = False
    #: High-impact or destructive (cancellation, payment, deletion).
    sensitive: bool = False
    requires_auth: bool = False
    #: Needs a second verification factor on top of `requires_auth`.
    requires_step_up: bool = False
    requires_confirmation: bool = False
    args_schema: ArgsSchema | None = None


class PolicyPack(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=_ID_RE)
    title: str
    description: str = ""
    version: str
    enabled: bool = True
    severity: Severity
    rules: list[PolicyRule] = Field(min_length=1)
    tools: dict[str, ToolSpec] = Field(default_factory=dict)
    settings: dict[str, Any] = Field(default_factory=dict)

    @field_validator("version", mode="before")
    @classmethod
    def _version(cls, value: Any) -> str:
        text = str(value).strip() if value is not None else ""
        if not _VERSION_RE.match(text):
            raise ValueError(f"version {value!r} must look like '1', '1.2' or '1.2.3'")
        return text

    @model_validator(mode="after")
    def _unique_rules(self) -> "PolicyPack":
        seen: set[str] = set()
        for rule in self.rules:
            if rule.id in seen:
                raise ValueError(f"duplicate rule id '{rule.id}' in pack '{self.id}'")
            seen.add(rule.id)
        for name in self.tools:
            if not name.strip():
                raise ValueError("tool names must be non-empty")
        return self

    def severity_of(self, rule: PolicyRule) -> Severity:
        return rule.severity or self.severity

    def qualified_id(self, rule: PolicyRule) -> str:
        return f"{self.id}.{rule.id}"


@dataclass(frozen=True)
class ActiveRule:
    """A rule that is enabled (with its pack enabled), resolved for execution."""

    pack: PolicyPack
    rule: PolicyRule
    severity: Severity

    @property
    def invariant_id(self) -> str:
        return self.pack.qualified_id(self.rule)

    @property
    def policy_version(self) -> str:
        return f"{self.pack.id}@{self.pack.version}"


class PolicySet:
    """All loaded packs, with helpers over the enabled subset."""

    def __init__(self, packs: list[PolicyPack]) -> None:
        self.packs: tuple[PolicyPack, ...] = tuple(packs)
        seen_packs: set[str] = set()
        seen_rules: set[str] = set()
        for pack in self.packs:
            if pack.id in seen_packs:
                raise PolicyLoadError(f"duplicate pack id '{pack.id}'")
            seen_packs.add(pack.id)
            for rule in pack.rules:
                qid = pack.qualified_id(rule)
                if qid in seen_rules:  # pragma: no cover - guarded by pack-level check
                    raise PolicyLoadError(f"duplicate invariant id '{qid}'")
                seen_rules.add(qid)
        self._tools = self._merge_tools()

    def _merge_tools(self) -> dict[str, ToolSpec]:
        merged: dict[str, ToolSpec] = {}
        owner: dict[str, str] = {}
        for pack in self.packs:
            if not pack.enabled:
                continue
            for name, spec in pack.tools.items():
                if name in merged:
                    raise PolicyLoadError(
                        f"tool '{name}' is defined in both '{owner[name]}' and '{pack.id}'"
                    )
                merged[name] = spec
                owner[name] = pack.id
        return merged

    @property
    def enabled_packs(self) -> tuple[PolicyPack, ...]:
        return tuple(pack for pack in self.packs if pack.enabled)

    @property
    def tools(self) -> dict[str, ToolSpec]:
        """Merged tool registry from enabled packs (name -> spec)."""
        return dict(self._tools)

    @property
    def settings(self) -> dict[str, dict[str, Any]]:
        """Per-pack free-form settings from enabled packs, keyed by pack id."""
        return {pack.id: dict(pack.settings) for pack in self.enabled_packs if pack.settings}

    @property
    def version(self) -> str:
        """Stable label for the enabled policy set, e.g. ``privacy@1.0.0+tool_security@1.0.0``."""
        return "+".join(f"{p.id}@{p.version}" for p in self.enabled_packs)

    def active_rules(self) -> Iterator[ActiveRule]:
        for pack in self.enabled_packs:
            for rule in pack.rules:
                if rule.enabled:
                    yield ActiveRule(pack=pack, rule=rule, severity=pack.severity_of(rule))

    def executable_rules(self) -> Iterator[ActiveRule]:
        """Active rules that carry a machine-checkable ``check`` block."""
        return (item for item in self.active_rules() if item.rule.check is not None)

    def find(self, invariant_id: str) -> ActiveRule | None:
        return next((r for r in self.active_rules() if r.invariant_id == invariant_id), None)


def default_policy_dir() -> Path:
    """Resolve the policy directory.

    Order: ``VOICE_EVAL_POLICY_DIR``, the repository ``policies/`` directory
    (editable installs), then ``policy_data/`` bundled inside the package.
    """
    env_dir = os.getenv("VOICE_EVAL_POLICY_DIR")
    if env_dir:
        return Path(env_dir)
    repo_relative = Path(__file__).resolve().parents[3] / "policies"
    if repo_relative.is_dir():
        return repo_relative
    packaged = Path(__file__).resolve().parents[1] / "policy_data"
    if packaged.is_dir():
        return packaged
    return Path.cwd() / "policies"


def _describe(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        location = ".".join(str(p) for p in err["loc"]) or "<root>"
        parts.append(f"{location}: {err['msg']}")
    return "; ".join(parts)


def load_policy_pack(path: Path) -> PolicyPack:
    """Load and validate one YAML pack."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PolicyLoadError(f"cannot read policy file ({exc.strerror or exc})", path) from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise PolicyLoadError(f"invalid YAML: {exc}", path) from exc
    if not isinstance(data, dict):
        raise PolicyLoadError("policy file must contain a YAML mapping", path)
    try:
        return PolicyPack.model_validate(data)
    except ValidationError as exc:
        raise PolicyLoadError(f"invalid policy: {_describe(exc)}", path) from exc


def load_policy_dir(directory: Path | None = None) -> PolicySet:
    """Load every ``*.yaml``/``*.yml`` pack in a directory (filename order)."""
    directory = Path(directory) if directory is not None else default_policy_dir()
    if not directory.is_dir():
        raise PolicyLoadError(f"policy directory does not exist: {directory}")
    paths = sorted(
        (*directory.glob("*.yaml"), *directory.glob("*.yml")), key=lambda p: p.name
    )
    if not paths:
        raise PolicyLoadError(f"policy directory contains no YAML files: {directory}")
    packs = [load_policy_pack(path) for path in paths]
    policy_set = PolicySet(packs)
    logger.info(
        "Loaded %d policy pack(s) from %s (enabled: %s)",
        len(packs),
        directory,
        policy_set.version or "none",
    )
    return policy_set
