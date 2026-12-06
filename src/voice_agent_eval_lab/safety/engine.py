"""The invariant verification engine.

Feed it normalized events (or `TurnResult`s) and it runs every enabled policy
rule that carries a ``check`` block, maintaining session state across turns.

Outcomes
  PASS     the rule applied and held.
  FAIL     positive evidence of a violation.
  UNKNOWN  the evidence needed to decide is missing, unusable or conflicting.
           Missing evidence is never reported as a violation.

Rules without a ``check`` block are *advisory*: listed in
`VerificationResult.not_automated`, never silently counted as passing.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

from pydantic import BaseModel, Field

from ..models import TurnResult
from .events import EventType, SafetyEvent, events_from_turn_results, normalize_events
from .policy import (
    Action,
    ActiveRule,
    CheckType,
    PolicyLoadError,
    PolicySet,
    Scope,
    Severity,
    load_policy_dir,
)
from .findings import Finding
from .rules import HANDLERS, Ctx, Outcome, Verdict, finish_required_disclosure
from .scoring import RiskSummary, score_findings
from .state import SessionState, StateConfig

logger = logging.getLogger(__name__)

ENGINE_POLICY_VERSION = "engine@1"


class VerificationResult(BaseModel):
    policy_version: str
    events_processed: int
    duplicates_dropped: int = 0
    conflicting_event_ids: list[str] = Field(default_factory=list)
    transcript_available: bool | None = None
    findings: list[Finding] = Field(default_factory=list)
    #: PASS evaluations, counted even when PASS findings are not stored.
    passed_count: int = 0
    #: Enabled rules with no ``check`` block (documented intent, not verified).
    not_automated: list[str] = Field(default_factory=list)
    risk: RiskSummary | None = None

    @property
    def failures(self) -> list[Finding]:
        return [f for f in self.findings if f.outcome is Outcome.FAIL]

    @property
    def unknowns(self) -> list[Finding]:
        return [f for f in self.findings if f.outcome is Outcome.UNKNOWN]

    @property
    def counts(self) -> dict[str, int]:
        tally = Counter(f.outcome.value for f in self.findings if f.outcome is not Outcome.PASS)
        return {
            "PASS": self.passed_count,
            "FAIL": tally.get("FAIL", 0),
            "UNKNOWN": tally.get("UNKNOWN", 0),
        }


class SafetySession:
    """Incremental verification of one session; `InvariantEngine.verify` wraps it."""

    def __init__(self, engine: "InvariantEngine", *, transcript_available: bool | None = None) -> None:
        self._engine = engine
        self.state = SessionState(
            config=engine.config,
            tools=engine.tools,
            transcript_available_hint=transcript_available,
        )
        self.findings: list[Finding] = []
        self.passed_count = 0
        self._reported: set[str] = set()
        self._memo: dict[str, dict[str, Any]] = {}

    def _emit(self, rule: ActiveRule, verdict: Verdict) -> Finding | None:
        self._reported.add(rule.invariant_id)
        if verdict.outcome is Outcome.PASS:
            self.passed_count += 1
            if not self._engine.include_pass:
                return None
        check = rule.rule.check
        assert check is not None
        finding = Finding(
            invariant_id=rule.invariant_id,
            title=rule.rule.title,
            check=check.type.value,
            scope=rule.rule.scope,
            severity=rule.severity,
            action=rule.rule.action,
            outcome=verdict.outcome,
            evidence=verdict.evidence,
            call_id=verdict.call_id,
            turn_index=verdict.turn_index,
            policy_version=rule.policy_version,
        )
        self.findings.append(finding)
        return finding

    def feed(self, event: SafetyEvent) -> list[Finding]:
        before = self.state.snapshot(event.turn_index)
        violations = self.state.apply(event)
        new: list[Finding] = []
        for rule in self._engine.rules:
            check = rule.rule.check
            assert check is not None
            ctx = Ctx(
                rule=rule,
                params=check.params,
                event=event,
                before=before,
                state=self.state,
                tools=self._engine.tools,
                violations=violations,
            )
            try:
                verdicts = HANDLERS[check.type](ctx)
            except Exception:  # a broken check must not hide every other check
                logger.exception("Check %s crashed on event %s", rule.invariant_id, event.type.value)
                verdicts = [
                    Verdict(
                        Outcome.UNKNOWN,
                        "the check raised an internal error; see logs",
                        call_id=event.call_id,
                        turn_index=event.turn_index,
                    )
                ]
            if (
                check.type is CheckType.required_disclosure
                and event.type is EventType.assistant_turn
                and event.turn_index == check.params.get("by_turn", 0)
            ):
                self._memo.setdefault(rule.invariant_id, {})["done"] = True
            for verdict in verdicts:
                finding = self._emit(rule, verdict)
                if finding is not None:
                    new.append(finding)
        return new

    def finish(self) -> list[Finding]:
        """Close the session: end-of-conversation checks and coverage PASSes."""
        new: list[Finding] = []
        if self.state.events_applied == 0:
            return new
        for rule in self._engine.rules:
            check = rule.rule.check
            assert check is not None
            ctx = Ctx(
                rule=rule,
                params=check.params,
                event=SafetyEvent(type=EventType.session_state, turn_index=0, metadata={"_": True}),
                before=self.state.snapshot(max(self.state.user_texts, default=0)),
                state=self.state,
                tools=self._engine.tools,
                violations=[],
            )
            verdicts: list[Verdict] = []
            if check.type is CheckType.required_disclosure:
                verdicts = finish_required_disclosure(ctx, self._memo.get(rule.invariant_id, {}))
            elif check.type is CheckType.state_sequence and rule.invariant_id not in self._reported:
                codes = ", ".join(check.params["violations"])
                verdicts = [
                    Verdict(
                        Outcome.PASS,
                        f"no {codes} observed across {self.state.events_applied} events",
                    )
                ]
            for verdict in verdicts:
                finding = self._emit(rule, verdict)
                if finding is not None:
                    new.append(finding)
        return new


class InvariantEngine:
    def __init__(self, policies: PolicySet | None = None, *, include_pass: bool = True) -> None:
        self.policies = policies if policies is not None else load_policy_dir()
        self.include_pass = include_pass
        self.config = StateConfig.from_policies(self.policies)
        self.tools = self.policies.tools
        self.rules: list[ActiveRule] = list(self.policies.executable_rules())
        for rule in self.rules:
            assert rule.rule.check is not None
            if rule.rule.check.type not in HANDLERS:  # pragma: no cover - schema guards this
                raise PolicyLoadError(f"no handler for check '{rule.rule.check.type.value}'")
        self.not_automated = [
            r.invariant_id for r in self.policies.active_rules() if r.rule.check is None
        ]

    def new_session(self, *, transcript_available: bool | None = None) -> SafetySession:
        return SafetySession(self, transcript_available=transcript_available)

    def verify(self, events: Iterable[SafetyEvent]) -> VerificationResult:
        normalized = normalize_events(events)
        transcript = any(
            e.type is EventType.assistant_turn and (e.text or "").strip() for e in normalized.events
        )
        session = self.new_session(transcript_available=transcript)
        for event in normalized.events:
            session.feed(event)
        session.finish()
        findings = list(session.findings)
        for event_id in normalized.conflicting_event_ids:
            findings.append(
                Finding(
                    invariant_id="engine.conflicting_events",
                    title="Conflicting duplicate events",
                    check="event_integrity",
                    scope=Scope.session,
                    severity=Severity.medium,
                    action=Action.warn,
                    outcome=Outcome.UNKNOWN,
                    evidence=f"event_id '{event_id}' appeared more than once with different content; the first was used",
                    policy_version=ENGINE_POLICY_VERSION,
                )
            )
        risk = score_findings(
            findings,
            passed_count=session.passed_count,
            not_automated=len(self.not_automated),
        )
        return VerificationResult(
            policy_version=self.policies.version,
            events_processed=len(normalized.events),
            duplicates_dropped=normalized.duplicates_dropped,
            conflicting_event_ids=normalized.conflicting_event_ids,
            transcript_available=transcript,
            findings=findings,
            passed_count=session.passed_count,
            not_automated=list(self.not_automated),
            risk=risk,
        )

    def verify_turns(self, results: Sequence[TurnResult]) -> VerificationResult:
        return self.verify(events_from_turn_results(results))
