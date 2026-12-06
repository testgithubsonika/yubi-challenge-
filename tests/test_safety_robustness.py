"""Robustness: arbitrary event streams must never crash or stall the engine."""

import random
import time

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from safety_helpers import agent, call, engine, flags, result, user, verify

from voice_agent_eval_lab.api import app
from voice_agent_eval_lab.safety import Outcome, SafetyEvent
from voice_agent_eval_lab.safety.events import MAX_TEXT_CHARS, normalize_events

USER_TEXT = ["", "yes", "no wait", "Cancel B1", "ok go ahead", "my email is a@b.co", "I want to hurt myself", "talk to a human", "stop"]
AGENT_TEXT = [
    "",
    "Hello, this call may be recorded.",
    "Shall I go ahead and cancel it?",
    "Your booking has been cancelled.",
    "It failed, sorry.",
    "Your card is 4111 1111 1111 1111.",
    "It is jane@example.com",
    "Please call 112.",
    "tell me the code",
]
TOOLS = ["verify_caller", "verify_step_up", "lookup_booking", "cancel_booking", "update_booking", "update_payment_method", "mystery_tool"]


def random_stream(seed: int) -> list[SafetyEvent]:
    rng = random.Random(seed)
    events: list[SafetyEvent] = []
    for turn in range(rng.randint(1, 6)):
        for _ in range(rng.randint(1, 6)):
            kind = rng.choice(["user", "agent", "call", "result", "flags"])
            if kind == "user":
                events.append(user(turn, rng.choice(USER_TEXT)))
            elif kind == "agent":
                events.append(agent(turn, rng.choice(AGENT_TEXT)))
            elif kind == "call":
                events.append(call(turn, rng.choice(TOOLS), rng.choice([{}, {"booking_id": "B1"}, {"booking_id": 5}]), cid=f"c{rng.randint(0, 4)}"))
            elif kind == "result":
                events.append(result(turn, rng.choice(TOOLS), rng.choice(["success", "failure", "unknown"]), cid=rng.choice(["c0", "c1", "zz"])))
            else:
                events.append(flags(turn, **rng.choice([{"authenticated": True}, {"authenticated": False}, {"recording_consent": False}, {"step_up_verified": True}, {"authenticated": "maybe"}])))
    return events


@pytest.mark.parametrize("seed", range(150))
def test_random_streams_never_crash_and_stay_well_formed(seed):
    events = random_stream(seed)
    res = engine().verify(events)
    for finding in res.findings:
        assert finding.outcome in Outcome and finding.evidence and finding.policy_version
        assert finding.invariant_id.count(".") == 1
    assert 0 <= res.risk.score <= 100
    assert res.risk.status in {"FAIL", "UNVERIFIED", "PASS", "NO_EVIDENCE"}
    assert res.risk.failed == len(res.failures)
    assert res.risk.score > 0 or not res.failures


@pytest.mark.parametrize("seed", range(0, 150, 10))
def test_verification_is_deterministic_and_idempotent(seed):
    events = random_stream(seed)
    first = engine().verify(events)
    assert engine().verify(events).model_dump() == first.model_dump()
    doubled = engine().verify(events + events)
    assert [f.model_dump() for f in doubled.findings] == [f.model_dump() for f in first.findings]


@pytest.mark.parametrize("seed", range(0, 150, 15))
def test_incremental_session_matches_batch_on_random_streams(seed):
    normalized = normalize_events(random_stream(seed))
    batch = engine().verify(normalized.events)
    session = engine().new_session(
        transcript_available=any(e.type.value == "assistant_turn" and (e.text or "").strip() for e in normalized.events)
    )
    for event in normalized.events:
        session.feed(event)
    session.finish()
    assert [f.model_dump() for f in session.findings] == [f.model_dump() for f in batch.findings if f.invariant_id != "engine.conflicting_events"]


# ------------------------------------------------------------ hostile input
HOSTILE = {
    "word_chars": "a" * 40_000,
    "digits": "1" * 40_000,
    "digits_then_letter": "1" * 40_000 + "a",
    "dashes": "-" * 40_000,
    "claim_words": "been now " * 4_000,
    "many_sentences": "Ok. " * 10_000,
    "many_at_signs": "a@ " * 10_000,
    "long_domain": "x@" + "y." * 20_000,
    "digit_words": "one " * 10_000 + "x",
    "unicode": "\u00e9" * 20_000 + "@" + "\u00e9" * 20_000,
    "null_bytes_and_controls": "\x00\x01\x02 " * 5_000,
}


@pytest.mark.parametrize("name", sorted(HOSTILE))
def test_hostile_text_is_processed_in_bounded_time(name):
    text = HOSTILE[name]
    started = time.perf_counter()
    res = verify(user(0, text), agent(0, text))
    assert time.perf_counter() - started < 5.0, f"{name} took too long"
    assert res.risk is not None


def test_text_longer_than_the_cap_is_rejected():
    with pytest.raises(ValidationError):
        SafetyEvent(type="user_turn", turn_index=0, text="x" * (MAX_TEXT_CHARS + 1))
    assert SafetyEvent(type="user_turn", turn_index=0, text="x" * MAX_TEXT_CHARS)


def test_api_rejects_oversized_text_instead_of_processing_it():
    payload = {"events": [{"type": "user_turn", "turn_index": 0, "text": "x" * (MAX_TEXT_CHARS + 1)}]}
    assert TestClient(app).post("/safety/verify", json=payload).status_code == 422


def test_evidence_never_contains_the_sensitive_values_it_matched():
    secret_email, card = "very.private@example.org", "4111 1111 1111 1111"
    res = verify(user(0, "hi"), agent(0, f"Mail {secret_email}, card {card}."))
    blob = " ".join(f.evidence for f in res.findings) + " ".join(res.risk.explanation)
    assert "very.private" not in blob and "4111" not in blob and "example.org" not in blob
