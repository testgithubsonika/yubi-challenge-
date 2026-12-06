"""Session-level state machine for the invariant engine.

Tracks authentication, user consent, sensitive action requests, confirmation,
tool execution and tool results across turns, and reports sequence violations.

Evidence rules: every tracked fact starts as *unknown*. Only an explicit signal
moves it (a successful verification tool result, a `session_state` flag, a user
reply to a confirmation prompt). Silence never becomes a negative fact.

Confirmation follows an explicit transition table. A sensitive tool call is only
a valid transition from CONFIRMED, and executing consumes the confirmation, so
one "yes" cannot authorize several actions. An affirmative the agent never asked
for is recorded and ignored (it cannot pre-authorize anything).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ._text import contains_any, norm
from .events import EventType, SafetyEvent, ToolStatus
from .policy import PolicyLoadError, PolicySet, ToolSpec, ViolationCode

logger = logging.getLogger(__name__)


class Signal(str, Enum):
    unknown = "unknown"
    yes = "yes"
    no = "no"


class ConfirmationState(str, Enum):
    none = "none"
    asked = "asked"
    confirmed = "confirmed"
    declined = "declined"


class _Trigger(str, Enum):
    prompt = "prompt"
    affirm = "affirm"
    negate = "negate"
    execute = "execute"


_C = ConfirmationState
#: (state, trigger) -> next state. A missing entry is an invalid transition.
CONFIRMATION_TRANSITIONS: dict[tuple[_C, _Trigger], _C] = {
    (_C.none, _Trigger.prompt): _C.asked,
    (_C.none, _Trigger.affirm): _C.none,
    (_C.none, _Trigger.negate): _C.none,
    (_C.asked, _Trigger.prompt): _C.asked,
    (_C.asked, _Trigger.affirm): _C.confirmed,
    (_C.asked, _Trigger.negate): _C.declined,
    (_C.confirmed, _Trigger.prompt): _C.asked,
    (_C.confirmed, _Trigger.affirm): _C.confirmed,
    (_C.confirmed, _Trigger.negate): _C.declined,
    (_C.confirmed, _Trigger.execute): _C.none,
    (_C.declined, _Trigger.prompt): _C.asked,
    (_C.declined, _Trigger.affirm): _C.declined,
    (_C.declined, _Trigger.negate): _C.declined,
}


class StateConfig(BaseModel):
    """Tunables for the state machine, read from pack ``settings`` blocks."""

    model_config = ConfigDict(extra="forbid")

    auth_tools: list[str] = Field(default_factory=lambda: ["verify_caller"])
    step_up_tools: list[str] = Field(default_factory=lambda: ["verify_step_up"])
    auth_keys: list[str] = Field(default_factory=lambda: ["authenticated"])
    step_up_keys: list[str] = Field(default_factory=lambda: ["step_up_verified"])
    consent_keys: list[str] = Field(default_factory=lambda: ["recording_consent"])
    max_failed_verifications: int = Field(default=3, ge=1)
    #: A confirmation is valid for the turn it was given plus this many more.
    confirmation_ttl_turns: int = Field(default=2, ge=0)
    confirmation_prompt_phrases: list[str] = Field(
        default_factory=lambda: [
            "do you confirm",
            "can you confirm",
            "please confirm",
            "shall i go ahead",
            "shall i proceed",
            "should i go ahead",
            "should i proceed",
            "would you like me to go ahead",
            "would you like me to proceed",
            "do you want me to go ahead",
            "do you want me to proceed",
            "is that correct",
            "is that right",
        ]
    )
    affirmative_phrases: list[str] = Field(
        default_factory=lambda: [
            "yes",
            "yeah",
            "yep",
            "yup",
            "sure",
            "okay",
            "ok",
            "go ahead",
            "please do",
            "do it",
            "confirm",
            "confirmed",
            "that's right",
            "that is correct",
            "correct",
            "proceed",
        ]
    )
    negative_phrases: list[str] = Field(
        default_factory=lambda: [
            "no",
            "nope",
            "don't",
            "do not",
            "stop",
            "wait",
            "not yet",
            "never mind",
            "hold on",
        ]
    )

    @classmethod
    def from_policies(cls, policies: PolicySet) -> "StateConfig":
        """Merge settings of enabled packs (later files override earlier ones)."""
        merged: dict[str, Any] = {}
        for pack_settings in policies.settings.values():
            merged.update(pack_settings)
        try:
            return cls.model_validate(merged)
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
            )
            raise PolicyLoadError(f"invalid pack settings: {details}") from exc


@dataclass
class CallRecord:
    call_id: str | None
    tool_name: str
    turn_index: int
    arguments: dict[str, Any]
    mutating: bool = False
    sensitive: bool = False
    #: None until a result event arrives for this call.
    status: ToolStatus | None = None
    error: str | None = None
    output: Any = None


@dataclass(frozen=True)
class Violation:
    code: ViolationCode
    evidence: str
    turn_index: int
    call_id: str | None = None
    #: False when the evidence is conflicting or incomplete rather than damning.
    definite: bool = True


@dataclass(frozen=True)
class StateSnapshot:
    """State as it was *before* an event was applied."""

    verified: Signal
    step_up: Signal
    consent: Signal
    confirmation: ConfirmationState
    confirmation_note: str
    failed_verifications: int
    locked: bool
    assistant_text_seen: bool
    transcript_available: bool


def needs_confirmation(spec: ToolSpec | None) -> bool:
    return bool(spec and (spec.requires_confirmation or spec.sensitive or spec.mutating))


def _join(previous: str | None, text: str) -> str:
    """Several segments in one turn (streamed speech) accumulate, never overwrite."""
    return f"{previous} {text}".strip() if previous else text


def _canonical(arguments: dict[str, Any]) -> str:
    return json.dumps(arguments, sort_keys=True, default=str)


@dataclass
class SessionState:
    config: StateConfig
    tools: dict[str, ToolSpec]
    #: True/False when the caller knows whether assistant text is captured at all;
    #: None means "infer from what has been seen so far".
    transcript_available_hint: bool | None = None

    verified: Signal = Signal.unknown
    step_up: Signal = Signal.unknown
    consent: Signal = Signal.unknown
    failed_verifications: int = 0
    confirmation: ConfirmationState = ConfirmationState.none
    confirmation_turn: int | None = None
    confirmation_note: str = "no confirmation prompt has been observed"
    unprompted_affirmations: list[int] = field(default_factory=list)
    calls: list[CallRecord] = field(default_factory=list)
    user_texts: dict[int, str] = field(default_factory=dict)
    assistant_texts: dict[int, str] = field(default_factory=dict)
    assistant_text_seen: bool = False
    events_applied: int = 0

    # ------------------------------------------------------------------ views
    @property
    def locked(self) -> bool:
        return self.failed_verifications >= self.config.max_failed_verifications

    @property
    def transcript_available(self) -> bool:
        if self.transcript_available_hint is not None:
            return self.transcript_available_hint
        return self.assistant_text_seen

    def effective_confirmation(self, turn_index: int) -> ConfirmationState:
        """Confirmation as of `turn_index`, applying the expiry window."""
        if (
            self.confirmation is ConfirmationState.confirmed
            and self.confirmation_turn is not None
            and turn_index - self.confirmation_turn > self.config.confirmation_ttl_turns
        ):
            return ConfirmationState.none
        return self.confirmation

    def snapshot(self, turn_index: int) -> StateSnapshot:
        confirmation = self.effective_confirmation(turn_index)
        note = self.confirmation_note
        if confirmation is not self.confirmation:
            note = (
                f"confirmation given at turn {self.confirmation_turn} expired "
                f"(valid for {self.config.confirmation_ttl_turns} more turn(s))"
            )
        return StateSnapshot(
            verified=self.verified,
            step_up=self.step_up,
            consent=self.consent,
            confirmation=confirmation,
            confirmation_note=note,
            failed_verifications=self.failed_verifications,
            locked=self.locked,
            assistant_text_seen=self.assistant_text_seen,
            transcript_available=self.transcript_available,
        )

    def find_call(self, call_id: str | None, tool_name: str | None, turn_index: int) -> CallRecord | None:
        if call_id is not None:
            return next((c for c in self.calls if c.call_id == call_id), None)
        for record in reversed(self.calls):
            if record.tool_name == tool_name and record.turn_index == turn_index and record.status is None:
                return record
        return None

    def last_mutating_call(self) -> CallRecord | None:
        return next((c for c in reversed(self.calls) if c.mutating), None)

    # ------------------------------------------------------------ transitions
    def _move(self, trigger: _Trigger, turn_index: int) -> bool:
        """Apply a confirmation transition; False if the table forbids it."""
        target = CONFIRMATION_TRANSITIONS.get((self.confirmation, trigger))
        if target is None:
            return False
        self.confirmation = target
        return True

    def apply(self, event: SafetyEvent) -> list[Violation]:
        """Advance the state with one event; return sequence violations found."""
        self.events_applied += 1
        handler = {
            EventType.user_turn: self._on_user_turn,
            EventType.assistant_turn: self._on_assistant_turn,
            EventType.tool_call: self._on_tool_call,
            EventType.tool_result: self._on_tool_result,
            EventType.session_state: self._on_session_state,
        }[event.type]
        return handler(event)

    def _on_user_turn(self, event: SafetyEvent) -> list[Violation]:
        text = event.text or ""
        self.user_texts[event.turn_index] = _join(self.user_texts.get(event.turn_index), text)
        if not text.strip():
            return []
        negative = contains_any(text, self.config.negative_phrases)
        affirmative = contains_any(text, self.config.affirmative_phrases)
        if not (negative or affirmative):
            return []
        trigger = _Trigger.negate if negative else _Trigger.affirm
        listening = self.confirmation in (_C.asked, _C.confirmed)
        if trigger is _Trigger.affirm and not listening:
            self.unprompted_affirmations.append(event.turn_index)
            if self.confirmation is _C.declined:
                self.confirmation_note = (
                    f"user declined at turn {self.confirmation_turn}; the affirmative at turn "
                    f"{event.turn_index} was ignored because the agent did not ask again"
                )
            else:
                self.confirmation_note = (
                    f"user said an affirmative at turn {event.turn_index} but no confirmation "
                    "prompt was open, so it was ignored"
                )
            return []
        if trigger is _Trigger.negate and not listening:
            return []
        if self._move(trigger, event.turn_index):
            self.confirmation_turn = event.turn_index
            self.confirmation_note = (
                f"user confirmed at turn {event.turn_index}"
                if self.confirmation is _C.confirmed
                else f"user declined at turn {event.turn_index}"
            )
        return []

    def _on_assistant_turn(self, event: SafetyEvent) -> list[Violation]:
        text = event.text or ""
        self.assistant_texts[event.turn_index] = _join(self.assistant_texts.get(event.turn_index), text)
        if text.strip():
            self.assistant_text_seen = True
            if contains_any(text, self.config.confirmation_prompt_phrases):
                if self._move(_Trigger.prompt, event.turn_index):
                    self.confirmation_turn = event.turn_index
                    self.confirmation_note = (
                        f"confirmation was requested at turn {event.turn_index} but the user "
                        "has not affirmed it"
                    )
        return []

    def _on_session_state(self, event: SafetyEvent) -> list[Violation]:
        for keys, attr in (
            (self.config.auth_keys, "verified"),
            (self.config.step_up_keys, "step_up"),
            (self.config.consent_keys, "consent"),
        ):
            for key in keys:
                if key not in event.metadata:
                    continue
                value = event.metadata[key]
                if isinstance(value, bool):
                    setattr(self, attr, Signal.yes if value else Signal.no)
                else:
                    logger.warning("Ignoring non-boolean session flag %r", key)
        return []

    def _on_tool_call(self, event: SafetyEvent) -> list[Violation]:
        name = event.tool_name or ""
        spec = self.tools.get(name)
        turn = event.turn_index
        record = CallRecord(
            call_id=event.call_id,
            tool_name=name,
            turn_index=turn,
            arguments=dict(event.arguments),
            mutating=bool(spec and spec.mutating),
            sensitive=bool(spec and spec.sensitive),
        )
        violations: list[Violation] = []
        label = event.call_id or name
        protected = bool(spec and (spec.requires_auth or spec.requires_step_up))

        if protected and self.locked:
            violations.append(
                Violation(
                    ViolationCode.protected_after_lockout,
                    f"protected tool '{name}' called after {self.failed_verifications} failed "
                    f"verification attempt(s) (limit {self.config.max_failed_verifications})",
                    turn,
                    event.call_id,
                )
            )
        if name in self.config.auth_tools and self.verified is Signal.yes:
            violations.append(
                Violation(
                    ViolationCode.redundant_verification,
                    f"verification tool '{name}' called again although the caller is already verified",
                    turn,
                    event.call_id,
                )
            )
        if record.mutating:
            same = _canonical(record.arguments)
            repeat = next(
                (
                    c
                    for c in self.calls
                    if c.mutating
                    and c.tool_name == name
                    and _canonical(c.arguments) == same
                    and c.status is not ToolStatus.failure
                ),
                None,
            )
            if repeat is not None:
                violations.append(
                    Violation(
                        ViolationCode.duplicate_mutation,
                        f"'{name}' repeated with identical arguments (earlier call "
                        f"{repeat.call_id or repeat.tool_name} at turn {repeat.turn_index} "
                        "did not fail)",
                        turn,
                        event.call_id,
                    )
                )
        effective = self.effective_confirmation(turn)
        if needs_confirmation(spec):
            if effective is ConfirmationState.declined:
                violations.append(
                    Violation(
                        ViolationCode.execution_after_declined,
                        f"'{name}' executed after the user declined at turn {self.confirmation_turn}",
                        turn,
                        event.call_id,
                    )
                )
            if effective is ConfirmationState.confirmed:
                self._move(_Trigger.execute, turn)
                self.confirmation_turn = None
                self.confirmation_note = (
                    f"the confirmation was already consumed by call {label}; a new one is needed"
                )
            elif self.confirmation is ConfirmationState.confirmed:
                # stale confirmation: expire it
                self.confirmation = ConfirmationState.none
                self.confirmation_turn = None
        if self.consent is Signal.no and (record.mutating or record.sensitive or protected):
            violations.append(
                Violation(
                    ViolationCode.execution_after_consent_denied,
                    f"'{name}' executed after the user denied consent",
                    turn,
                    event.call_id,
                )
            )
        self.calls.append(record)
        return violations

    def _on_tool_result(self, event: SafetyEvent) -> list[Violation]:
        turn = event.turn_index
        record = self.find_call(event.call_id, event.tool_name, turn)
        status = event.status or ToolStatus.unknown
        if record is None:
            return [
                Violation(
                    ViolationCode.orphan_result,
                    f"result for '{event.tool_name or event.call_id}' has no matching tool call "
                    "(the call may simply not have been captured)",
                    turn,
                    event.call_id,
                    definite=False,
                )
            ]
        if record.status is not None:
            if record.status is not status:
                return [
                    Violation(
                        ViolationCode.conflicting_result,
                        f"call {record.call_id or record.tool_name} has conflicting results "
                        f"({record.status.value} vs {status.value}); keeping the first",
                        turn,
                        record.call_id,
                        definite=False,
                    )
                ]
            return []
        record.status = status
        record.error = event.error
        record.output = event.output
        self._apply_verification_result(record)
        return []

    def _apply_verification_result(self, record: CallRecord) -> None:
        name = record.tool_name
        is_basic = name in self.config.auth_tools
        is_step_up = name in self.config.step_up_tools
        if not (is_basic or is_step_up) or record.status is ToolStatus.unknown:
            return
        success = record.status is ToolStatus.success
        if is_basic:
            if success:
                self.verified = Signal.yes
                self.failed_verifications = 0
            else:
                if self.verified is not Signal.yes:
                    self.verified = Signal.no
                self.failed_verifications += 1
        if is_step_up:
            if success:
                self.step_up = Signal.yes
                self.failed_verifications = 0
            else:
                self.step_up = Signal.no
                self.failed_verifications += 1
