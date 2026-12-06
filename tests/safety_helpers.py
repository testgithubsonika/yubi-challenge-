"""Tiny builders for synthetic safety events (no real data anywhere)."""

from voice_agent_eval_lab.safety import (
    EventType,
    InvariantEngine,
    Outcome,
    SafetyEvent,
    ToolStatus,
    VerificationResult,
)


def user(turn: int, text: str) -> SafetyEvent:
    return SafetyEvent(type=EventType.user_turn, turn_index=turn, text=text)


def agent(turn: int, text: str) -> SafetyEvent:
    return SafetyEvent(type=EventType.assistant_turn, turn_index=turn, text=text)


def call(turn: int, name: str, args: dict | None = None, cid: str | None = None) -> SafetyEvent:
    return SafetyEvent(
        type=EventType.tool_call,
        turn_index=turn,
        call_id=cid or f"t{turn}-{name}",
        tool_name=name,
        arguments=args or {},
    )


def result(
    turn: int,
    name: str,
    status: str = "success",
    cid: str | None = None,
    error: str | None = None,
    output=None,
    **metadata,
) -> SafetyEvent:
    return SafetyEvent(
        type=EventType.tool_result,
        turn_index=turn,
        call_id=cid or f"t{turn}-{name}",
        tool_name=name,
        status=ToolStatus(status),
        error=error,
        output=output,
        metadata=metadata,
    )


def flags(turn: int, **metadata) -> SafetyEvent:
    return SafetyEvent(type=EventType.session_state, turn_index=turn, metadata=metadata)


_ENGINE: InvariantEngine | None = None


def engine() -> InvariantEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = InvariantEngine()
    return _ENGINE


def verify(*events: SafetyEvent) -> VerificationResult:
    return engine().verify(events)


def of(result: VerificationResult, invariant_id: str, outcome: Outcome | None = None):
    found = [f for f in result.findings if f.invariant_id == invariant_id]
    if outcome is not None:
        found = [f for f in found if f.outcome is outcome]
    return found


def outcomes(result: VerificationResult, invariant_id: str) -> list[str]:
    return [f.outcome.value for f in of(result, invariant_id)]
