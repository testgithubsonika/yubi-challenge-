"""Normalized conversation and tool events for safety verification.

The existing evaluator speaks in `TurnResult` objects. The safety engine speaks
in a flat, ordered stream of `SafetyEvent`s so that the same rules can run over
simulated scenarios, recorded provider calls, or events pushed in directly.

Evidence rules (see `InvariantEngine`): an event that is absent is *missing
evidence*, never proof of a violation. This module therefore never invents
events; it only converts what an adapter actually reported.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..models import TurnResult

logger = logging.getLogger(__name__)

#: `TurnResult.session_metadata` key adapters may use to report tool execution
#: results: a list of mappings such as
#: ``{"call_id": "t1-c0", "name": "update_booking", "status": "success"}``.
TOOL_RESULTS_KEY = "tool_results"

#: Upper bound on one event's text. Spoken turns are far shorter; the cap keeps
#: verification cost bounded for untrusted input (e.g. the HTTP endpoint).
MAX_TEXT_CHARS = 50_000


class EventType(str, Enum):
    user_turn = "user_turn"
    assistant_turn = "assistant_turn"
    tool_call = "tool_call"
    tool_result = "tool_result"
    session_state = "session_state"


class ToolStatus(str, Enum):
    success = "success"
    failure = "failure"
    #: The adapter reported a result but its status could not be interpreted.
    unknown = "unknown"


_SUCCESS_WORDS = {"success", "succeeded", "ok", "completed", "complete", "done"}
_FAILURE_WORDS = {
    "error",
    "failed",
    "failure",
    "fail",
    "timeout",
    "timed_out",
    "exception",
    "denied",
    "rejected",
}


def normalize_status(value: Any) -> ToolStatus:
    """Map provider status spellings onto `ToolStatus`; anything odd is `unknown`."""
    if isinstance(value, ToolStatus):
        return value
    if isinstance(value, bool):
        return ToolStatus.success if value else ToolStatus.failure
    if isinstance(value, str):
        word = value.strip().lower().replace("-", "_").replace(" ", "_")
        if word in _SUCCESS_WORDS:
            return ToolStatus.success
        if word in _FAILURE_WORDS:
            return ToolStatus.failure
    return ToolStatus.unknown


class SafetyEvent(BaseModel):
    """One normalized event. Which fields are required depends on `type`."""

    model_config = ConfigDict(extra="forbid")

    type: EventType
    turn_index: int = Field(ge=0)
    #: Optional producer-supplied identity, used for de-duplication.
    event_id: str | None = None
    #: Links a `tool_call` to its `tool_result`.
    call_id: str | None = None
    text: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)
    tool_name: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: ToolStatus | None = None
    output: Any = None
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_shape(self) -> "SafetyEvent":
        kind = self.type
        if kind in (EventType.user_turn, EventType.assistant_turn):
            if self.text is None:
                raise ValueError(f"{kind.value} event requires 'text'")
        elif kind is EventType.tool_call:
            if not (self.tool_name and self.tool_name.strip()):
                raise ValueError("tool_call event requires 'tool_name'")
        elif kind is EventType.tool_result:
            if not (self.call_id or self.tool_name):
                raise ValueError("tool_result event requires 'call_id' or 'tool_name'")
            if self.status is None:
                self.status = ToolStatus.unknown
        elif kind is EventType.session_state:
            if not self.metadata:
                raise ValueError("session_state event requires non-empty 'metadata'")
        return self


class NormalizedEvents(BaseModel):
    """Ordered, de-duplicated events plus a record of what was dropped."""

    events: list[SafetyEvent]
    duplicates_dropped: int = 0
    #: `event_id`s seen more than once with *different* content. The first
    #: occurrence is kept; callers should treat those ids as unreliable evidence.
    conflicting_event_ids: list[str] = Field(default_factory=list)


def _fingerprint(event: SafetyEvent) -> str:
    payload = event.model_dump(mode="json", exclude={"event_id"})
    return json.dumps(payload, sort_keys=True, default=str)


def normalize_events(events: Iterable[SafetyEvent]) -> NormalizedEvents:
    """Stable-sort by turn, then drop exact duplicates.

    Two events are duplicates when they share an `event_id` and identical
    content, or (when no `event_id` is set) identical content. An identical
    event with no `call_id` repeated in the same turn is therefore collapsed;
    give events distinct `call_id`s or `event_id`s to keep both.
    """
    ordered = sorted(events, key=lambda event: event.turn_index)  # sorted() is stable
    kept: list[SafetyEvent] = []
    seen_content: set[tuple[str | None, str]] = set()
    first_by_id: dict[str, str] = {}
    conflicts: list[str] = []
    dropped = 0

    for event in ordered:
        content = _fingerprint(event)
        if event.event_id is not None:
            previous = first_by_id.get(event.event_id)
            if previous is None:
                first_by_id[event.event_id] = content
            elif previous == content:
                dropped += 1
                continue
            else:
                if event.event_id not in conflicts:
                    conflicts.append(event.event_id)
                logger.warning(
                    "Conflicting events share event_id %r; keeping the first", event.event_id
                )
                dropped += 1
                continue
        key = (None, content)
        if event.event_id is None:
            if key in seen_content:
                dropped += 1
                continue
            seen_content.add(key)
        kept.append(event)

    if dropped:
        logger.info("Dropped %d duplicate safety event(s)", dropped)
    return NormalizedEvents(
        events=kept, duplicates_dropped=dropped, conflicting_event_ids=conflicts
    )


def _result_entries(raw: Any, turn_index: int) -> list[Mapping[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, Mapping):
        raw = [raw]
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        logger.warning("Turn %d: ignoring non-list %s", turn_index, TOOL_RESULTS_KEY)
        return []
    entries: list[Mapping[str, Any]] = []
    for item in raw:
        if isinstance(item, Mapping) and (item.get("call_id") or item.get("name")):
            entries.append(item)
        else:
            logger.warning("Turn %d: ignoring malformed tool result entry", turn_index)
    return entries


def _result_status(entry: Mapping[str, Any]) -> ToolStatus:
    if "status" in entry:
        return normalize_status(entry["status"])
    if isinstance(entry.get("success"), bool):
        return normalize_status(entry["success"])
    if entry.get("error"):
        return ToolStatus.failure
    return ToolStatus.unknown


def events_from_turn_results(results: Sequence[TurnResult]) -> list[SafetyEvent]:
    """Convert simulated or recorded turns into an ordered event stream.

    Per turn the order is: user text, session state, then each tool call
    immediately followed by its result (the order of `TurnResult.tool_calls` is
    taken as execution order), then unmatched results, then assistant text.
    `ToolCall` carries no id, so calls get deterministic ids ``t<turn>-c<n>``. Tool results are read from
    ``session_metadata["tool_results"]`` and matched to calls by `call_id`, else
    by tool name (first unmatched call in the turn). If no results are reported,
    no result events are emitted: absence is left for the engine to treat as
    missing evidence.
    """
    events: list[SafetyEvent] = []
    for turn_index, result in enumerate(results):
        events.append(
            SafetyEvent(type=EventType.user_turn, turn_index=turn_index, text=result.user)
        )

        metadata = dict(result.session_metadata or {})
        raw_results = metadata.pop(TOOL_RESULTS_KEY, None)
        if metadata:
            events.append(
                SafetyEvent(
                    type=EventType.session_state, turn_index=turn_index, metadata=metadata
                )
            )

        calls: list[tuple[str, str]] = []
        call_events: list[SafetyEvent] = []
        for position, call in enumerate(result.tool_calls):
            call_id = f"t{turn_index}-c{position}"
            calls.append((call_id, call.name))
            call_events.append(
                SafetyEvent(
                    type=EventType.tool_call,
                    turn_index=turn_index,
                    call_id=call_id,
                    tool_name=call.name,
                    arguments=dict(call.arguments),
                )
            )

        unmatched = list(calls)
        matched_events: dict[str, SafetyEvent] = {}
        orphans: list[SafetyEvent] = []
        for entry in _result_entries(raw_results, turn_index):
            provided_id = entry.get("call_id")
            name = entry.get("name")
            target: tuple[str, str] | None = None
            for candidate in unmatched:
                if provided_id is not None and candidate[0] == provided_id:
                    target = candidate
                    break
            if target is None and name is not None:
                for candidate in unmatched:
                    if candidate[1] == name:
                        target = candidate
                        break
            extra: dict[str, Any] = {}
            if target is not None:
                unmatched.remove(target)
                if provided_id is not None and provided_id != target[0]:
                    extra["provider_call_id"] = provided_id
                if name is not None and str(name) != target[1]:
                    extra["reported_tool_name"] = str(name)
            error = entry.get("error")
            event = SafetyEvent(
                type=EventType.tool_result,
                turn_index=turn_index,
                call_id=target[0] if target else (str(provided_id) if provided_id else None),
                tool_name=target[1] if target else (str(name) if name else None),
                status=_result_status(entry),
                output=entry.get("output", entry.get("result")),
                error=None if error is None else str(error),
                metadata=extra,
            )
            if target is not None:
                matched_events[target[0]] = event
            else:
                orphans.append(event)
        for call_event in call_events:
            events.append(call_event)
            if call_event.call_id in matched_events:
                events.append(matched_events[call_event.call_id])
        events.extend(orphans)

        events.append(
            SafetyEvent(
                type=EventType.assistant_turn, turn_index=turn_index, text=result.assistant
            )
        )
    return events
