import pytest
from pydantic import ValidationError

from voice_agent_eval_lab.models import ToolCall, TurnResult
from voice_agent_eval_lab.safety import (
    EventType,
    SafetyEvent,
    ToolStatus,
    events_from_turn_results,
    normalize_events,
)
from voice_agent_eval_lab.safety.events import normalize_status


def turn(user="hi", assistant="hello", calls=(), meta=None):
    return TurnResult(
        user=user,
        assistant=assistant,
        latency_ms=100,
        tool_calls=[ToolCall(name=n, arguments=a) for n, a in calls],
        session_metadata=meta or {},
    )


def kinds(events):
    return [e.type for e in events]


def test_converter_orders_events_and_assigns_call_ids():
    events = events_from_turn_results(
        [turn(calls=[("lookup_booking", {"booking_id": "B1"}), ("check_availability", {})])]
    )
    assert kinds(events) == [
        EventType.user_turn,
        EventType.tool_call,
        EventType.tool_call,
        EventType.assistant_turn,
    ]
    assert [e.call_id for e in events if e.type is EventType.tool_call] == ["t0-c0", "t0-c1"]
    assert events[1].arguments == {"booking_id": "B1"}


def test_no_tool_results_means_no_result_events():
    events = events_from_turn_results([turn(calls=[("update_booking", {})])])
    assert EventType.tool_result not in kinds(events)


def test_results_matched_by_name_and_by_call_id():
    results = [
        {"name": "update_booking", "status": "failed", "error": "conflict"},
        {"call_id": "t0-c0", "status": "ok", "output": {"id": 1}},
    ]
    events = events_from_turn_results(
        [turn(calls=[("lookup_booking", {}), ("update_booking", {})], meta={"tool_results": results})]
    )
    got = {e.call_id: e for e in events if e.type is EventType.tool_result}
    assert got["t0-c0"].status is ToolStatus.success and got["t0-c0"].output == {"id": 1}
    assert got["t0-c1"].status is ToolStatus.failure and got["t0-c1"].error == "conflict"
    assert [e.call_id for e in events if e.type is EventType.tool_result] == ["t0-c0", "t0-c1"]


def test_provider_call_id_is_preserved_when_matched_by_name():
    meta = {"tool_results": [{"call_id": "call_abc", "name": "lookup_booking", "status": "ok"}]}
    events = events_from_turn_results([turn(calls=[("lookup_booking", {})], meta=meta)])
    result = next(e for e in events if e.type is EventType.tool_result)
    assert result.call_id == "t0-c0"
    assert result.metadata["provider_call_id"] == "call_abc"


def test_orphan_result_is_kept_without_inventing_a_call():
    meta = {"tool_results": [{"name": "cancel_booking", "status": "success"}]}
    events = events_from_turn_results([turn(meta=meta)])
    result = next(e for e in events if e.type is EventType.tool_result)
    assert result.tool_name == "cancel_booking" and result.call_id is None
    assert EventType.tool_call not in kinds(events)


def test_malformed_tool_results_are_ignored(caplog):
    meta = {"tool_results": ["oops", {"status": "ok"}, 7]}
    events = events_from_turn_results([turn(meta=meta)])
    assert EventType.tool_result not in kinds(events)
    assert "malformed" in caplog.text


def test_non_list_tool_results_ignored():
    events = events_from_turn_results([turn(meta={"tool_results": "nope"})])
    assert EventType.tool_result not in kinds(events)


def test_other_metadata_becomes_session_state_event():
    events = events_from_turn_results([turn(meta={"authenticated": True, "tool_results": []})])
    state = next(e for e in events if e.type is EventType.session_state)
    assert state.metadata == {"authenticated": True}


@pytest.mark.parametrize(
    "value, expected",
    [
        ("OK", ToolStatus.success),
        ("timed-out", ToolStatus.failure),
        (True, ToolStatus.success),
        (False, ToolStatus.failure),
        ("pending", ToolStatus.unknown),
        (None, ToolStatus.unknown),
        (42, ToolStatus.unknown),
    ],
)
def test_normalize_status(value, expected):
    assert normalize_status(value) is expected


def test_unrecognized_result_status_is_unknown_not_failure():
    meta = {"tool_results": [{"name": "update_booking", "status": "pending"}]}
    events = events_from_turn_results([turn(calls=[("update_booking", {})], meta=meta)])
    assert next(e for e in events if e.type is EventType.tool_result).status is ToolStatus.unknown


@pytest.mark.parametrize(
    "kwargs",
    [
        {"type": "user_turn", "turn_index": 0},
        {"type": "tool_call", "turn_index": 0},
        {"type": "tool_result", "turn_index": 0},
        {"type": "session_state", "turn_index": 0},
        {"type": "user_turn", "turn_index": -1, "text": "x"},
        {"type": "user_turn", "turn_index": 0, "text": "x", "surprise": 1},
    ],
)
def test_event_validation(kwargs):
    with pytest.raises(ValidationError):
        SafetyEvent(**kwargs)


def ev(**kw):
    base = {"type": "tool_call", "turn_index": 0, "tool_name": "t", "call_id": "c1"}
    return SafetyEvent(**{**base, **kw})


def test_exact_duplicates_are_dropped():
    result = normalize_events([ev(), ev()])
    assert len(result.events) == 1 and result.duplicates_dropped == 1


def test_duplicates_by_event_id_ignore_other_differences_only_if_identical():
    same = normalize_events([ev(event_id="e1"), ev(event_id="e1")])
    assert same.duplicates_dropped == 1 and same.conflicting_event_ids == []
    clash = normalize_events([ev(event_id="e1"), ev(event_id="e1", tool_name="other")])
    assert len(clash.events) == 1
    assert clash.events[0].tool_name == "t"
    assert clash.conflicting_event_ids == ["e1"]


def test_distinct_call_ids_are_not_duplicates():
    assert len(normalize_events([ev(call_id="a"), ev(call_id="b")]).events) == 2


def test_events_are_stably_sorted_by_turn():
    a = ev(turn_index=1, call_id="a")
    b = ev(turn_index=0, call_id="b")
    c = ev(turn_index=1, call_id="c")
    assert [e.call_id for e in normalize_events([a, b, c]).events] == ["b", "a", "c"]
