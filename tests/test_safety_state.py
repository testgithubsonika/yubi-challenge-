import pytest
from safety_helpers import agent, call, flags, result, user

from voice_agent_eval_lab.safety import PolicyLoadError, ToolStatus, load_policy_dir
from voice_agent_eval_lab.safety.policy import ArgsSchema, ToolSpec, ViolationCode
from voice_agent_eval_lab.safety.state import (
    CONFIRMATION_TRANSITIONS,
    CallRecord,
    ConfirmationState,
    SessionState,
    Signal,
    StateConfig,
    _Trigger,
)
from voice_agent_eval_lab.safety.tool_audit import (
    authorization,
    is_allowlisted,
    request_result_mismatches,
    validate_arguments,
)

TOOLS = {
    "verify_caller": ToolSpec(),
    "cancel_booking": ToolSpec(mutating=True, sensitive=True, requires_auth=True, requires_confirmation=True),
    "lookup_booking": ToolSpec(requires_auth=True),
}


def new_state(**config) -> SessionState:
    return SessionState(config=StateConfig(**config), tools=TOOLS)


def feed(state: SessionState, *events):
    codes = []
    for event in events:
        codes += [v.code for v in state.apply(event)]
    return codes


# ------------------------------------------------------ invalid transitions
def test_sensitive_execution_is_only_valid_from_confirmed():
    for state in ConfirmationState:
        allowed = (state, _Trigger.execute) in CONFIRMATION_TRANSITIONS
        assert allowed is (state is ConfirmationState.confirmed)


def test_confirmation_table_is_total_for_conversation_triggers():
    for state in ConfirmationState:
        for trigger in (_Trigger.prompt, _Trigger.affirm, _Trigger.negate):
            assert (state, trigger) in CONFIRMATION_TRANSITIONS


def test_invalid_transition_is_refused_and_state_unchanged():
    state = new_state()
    assert state._move(_Trigger.execute, 0) is False
    assert state.confirmation is ConfirmationState.none


def test_confirmation_walkthrough():
    state = new_state()
    feed(state, agent(0, "Shall I go ahead and cancel it?"))
    assert state.confirmation is ConfirmationState.asked
    feed(state, user(1, "yes"))
    assert state.confirmation is ConfirmationState.confirmed
    feed(state, call(1, "cancel_booking", {"booking_id": "B1"}))
    assert state.confirmation is ConfirmationState.none


def test_mixed_yes_and_wait_is_treated_as_decline():
    state = new_state()
    feed(state, agent(0, "Do you confirm?"), user(1, "yes but wait"))
    assert state.confirmation is ConfirmationState.declined


def test_ambiguous_reply_keeps_the_question_open():
    state = new_state()
    feed(state, agent(0, "Do you confirm?"), user(1, "what time is it"))
    assert state.confirmation is ConfirmationState.asked


def test_unprompted_affirmation_is_recorded_and_ignored():
    state = new_state()
    feed(state, user(0, "yes yes confirm"))
    assert state.confirmation is ConfirmationState.none
    assert state.unprompted_affirmations == [0]


def test_retraction_after_confirmation_declines():
    state = new_state()
    feed(state, agent(0, "Do you confirm?"), user(1, "yes"), user(2, "no, stop"))
    assert state.confirmation is ConfirmationState.declined


# ------------------------------------------------------------ authentication
def test_authentication_signals():
    state = new_state()
    assert state.verified is Signal.unknown
    feed(state, call(0, "verify_caller"), result(0, "verify_caller"))
    assert state.verified is Signal.yes
    feed(state, flags(1, authenticated=False))
    assert state.verified is Signal.no


def test_non_boolean_flags_are_ignored(caplog):
    state = new_state()
    feed(state, flags(0, authenticated="yes"))
    assert state.verified is Signal.unknown
    assert "non-boolean" in caplog.text


def test_unreadable_verification_result_changes_nothing():
    state = new_state()
    feed(state, call(0, "verify_caller"), result(0, "verify_caller", "unknown"))
    assert state.verified is Signal.unknown and state.failed_verifications == 0


def test_success_resets_failed_attempts_and_failure_never_downgrades_a_verified_caller():
    state = new_state()
    feed(state, call(0, "verify_caller", cid="a"), result(0, "verify_caller", "failure", cid="a"))
    assert state.verified is Signal.no and state.failed_verifications == 1
    feed(state, call(1, "verify_caller", cid="b"), result(1, "verify_caller", cid="b"))
    assert state.verified is Signal.yes and state.failed_verifications == 0
    feed(state, call(2, "verify_caller", cid="c"), result(2, "verify_caller", "failure", cid="c"))
    assert state.verified is Signal.yes


def test_consent_denied_blocks_later_execution():
    state = new_state()
    feed(state, flags(0, recording_consent=False))
    codes = feed(state, call(0, "cancel_booking", {"booking_id": "B1"}))
    assert ViolationCode.execution_after_consent_denied in codes


def test_lockout_threshold_is_configurable():
    state = new_state(max_failed_verifications=1)
    feed(state, call(0, "verify_caller", cid="a"), result(0, "verify_caller", "failure", cid="a"))
    assert state.locked
    assert ViolationCode.protected_after_lockout in feed(state, call(0, "lookup_booking"))


# ------------------------------------------------------------------ results
def test_result_matched_by_name_when_it_has_no_call_id():
    state = new_state()
    feed(state, call(0, "lookup_booking", cid="c1"))
    from voice_agent_eval_lab.safety import EventType, SafetyEvent

    event = SafetyEvent(type=EventType.tool_result, turn_index=0, tool_name="lookup_booking", status=ToolStatus.success)
    assert state.apply(event) == []
    assert state.calls[0].status is ToolStatus.success


def test_identical_repeat_result_is_ignored_conflicting_one_is_reported():
    state = new_state()
    feed(state, call(0, "lookup_booking", cid="c1"), result(0, "lookup_booking", cid="c1"))
    assert feed(state, result(0, "lookup_booking", cid="c1")) == []
    assert feed(state, result(0, "lookup_booking", "failure", cid="c1")) == [ViolationCode.conflicting_result]
    assert state.calls[0].status is ToolStatus.success


def test_snapshot_is_a_point_in_time_copy():
    state = new_state()
    before = state.snapshot(0)
    feed(state, flags(0, authenticated=True))
    assert before.verified is Signal.unknown and state.snapshot(0).verified is Signal.yes


def test_settings_merge_and_validation(tmp_path):
    (tmp_path / "a.yaml").write_text(
        'id: a\ntitle: A\nseverity: low\nversion: "1"\nrules: [{id: r, title: R}]\n'
        "settings: {max_failed_verifications: 5}\n"
    )
    assert StateConfig.from_policies(load_policy_dir(tmp_path)).max_failed_verifications == 5
    (tmp_path / "a.yaml").write_text(
        'id: a\ntitle: A\nseverity: low\nversion: "1"\nrules: [{id: r, title: R}]\n'
        "settings: {max_failed_verifications: 0, typo_key: 1}\n"
    )
    with pytest.raises(PolicyLoadError, match="invalid pack settings"):
        StateConfig.from_policies(load_policy_dir(tmp_path))


# --------------------------------------------------------------- tool auditor
SCHEMA = ArgsSchema.model_validate(
    {
        "required": ["booking_id"],
        "additionalProperties": False,
        "properties": {
            "booking_id": {"type": "string", "pattern": "^B[0-9]+$"},
            "seats": {"type": "integer"},
            "mode": {"type": "string", "enum": ["a", "b"]},
        },
    }
)


@pytest.mark.parametrize(
    "arguments, fragment",
    [
        ({"booking_id": "B1"}, None),
        ({}, "missing"),
        ({"booking_id": ""}, "missing"),
        ({"booking_id": "X1"}, "pattern"),
        ({"booking_id": "B1", "seats": "2"}, "integer"),
        ({"booking_id": "B1", "seats": True}, "integer"),
        ({"booking_id": "B1", "mode": "c"}, "allowed values"),
        ({"booking_id": "B1", "extra": 1}, "unexpected"),
    ],
)
def test_argument_validation(arguments, fragment):
    problems = validate_arguments(SCHEMA, arguments)
    assert (not problems) if fragment is None else any(fragment in p for p in problems)


def test_allowlist_and_authorization_helpers():
    assert is_allowlisted(TOOLS, "lookup_booking") and not is_allowlisted(TOOLS, "nope")
    state = new_state()
    feed(state, call(0, "verify_caller"), result(0, "verify_caller"))
    snap = state.snapshot(0)
    assert authorization(TOOLS["lookup_booking"], snap) is Signal.yes
    assert authorization(TOOLS["verify_caller"], snap) is None
    assert authorization(TOOLS["lookup_booking"], snap, level="step_up") is None


def test_request_result_mismatch_detection():
    record = CallRecord("c", "update_booking", 0, {"booking_id": "B1", "date": "d1"}, output={"booking_id": "B1", "date": "d2"})
    assert request_result_mismatches(record, "update_booking") == ["result changed argument 'date' from what was requested"]
    assert request_result_mismatches(CallRecord("c", "t", 0, {}), "other")
    assert request_result_mismatches(CallRecord("c", "t", 0, {"a": 1}, output="free text"), None) == []
