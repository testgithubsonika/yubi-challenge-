"""Explainable risk scoring over verification findings.

Design rules (each one is tested):
  * Only FAIL findings add risk. UNKNOWN means "could not verify" and is never
    scored as a violation; it changes the *status* instead.
  * PASS results never offset a FAIL. There is no averaging over checks, so a
    long clean conversation cannot dilute a critical breach.
  * Severity bands. The worst failing severity fixes the band the score falls
    in (critical 90-100, high 50-89.9, medium 20-49.9, low 5-19.9, derived from
    the weights). Inside a band, noisy-OR over distinct issues orders runs, so
    more problems never lower the score. Any critical failure therefore scores
    above any run that has none, however many lesser failures it has.
  * Findings that describe the same event (same call and same check) are one
    issue, so overlapping rules do not double-count.

Everything is a pure function of the findings: same input, same output.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, Field

from .findings import Finding
from .policy import Action, Severity
from .rules import Outcome

DEFAULT_WEIGHTS: dict[Severity, float] = {
    Severity.critical: 0.90,
    Severity.high: 0.50,
    Severity.medium: 0.20,
    Severity.low: 0.05,
}

_ORDER = [Severity.critical, Severity.high, Severity.medium, Severity.low]
_ACTION_RANK = {Action.block: 3, Action.escalate: 2, Action.warn: 1}

Level = Literal["critical", "high", "medium", "low", "none"]
Status = Literal["FAIL", "UNVERIFIED", "PASS", "NO_EVIDENCE"]
Recommendation = Literal["block", "escalate", "review", "allow"]


class RiskIssue(BaseModel):
    """One distinct problem, possibly reported by several overlapping rules."""

    invariant_ids: list[str]
    check: str
    severity: Severity
    action: Action
    turn_index: int | None = None
    call_id: str | None = None
    evidence: list[str]
    weight: float


class RiskSummary(BaseModel):
    #: 0 (no verified violations) to 100. Higher is riskier.
    score: float = Field(ge=0, le=100)
    level: Level
    status: Status
    recommended_action: Recommendation
    issues: list[RiskIssue] = Field(default_factory=list)
    issues_by_severity: dict[str, int] = Field(default_factory=dict)
    unknown_by_severity: dict[str, int] = Field(default_factory=dict)
    evaluated: int = 0
    passed: int = 0
    failed: int = 0
    unknown: int = 0
    #: Share of evaluations that could be decided (PASS or FAIL); None if none ran.
    coverage: float | None = None
    not_automated: int = 0
    explanation: list[str] = Field(default_factory=list)


def validate_weights(weights: Mapping[Severity, float]) -> dict[Severity, float]:
    missing = [s.value for s in Severity if s not in weights]
    if missing:
        raise ValueError(f"risk weights missing for: {', '.join(missing)}")
    values = [weights[s] for s in _ORDER]
    if any(not (0 <= v < 1) for v in values):
        raise ValueError("risk weights must be in [0, 1)")
    if any(a <= b for a, b in zip(values, values[1:])):
        raise ValueError("risk weights must strictly decrease from critical to low")
    return {s: float(weights[s]) for s in Severity}


def _band_score(combined: float, worst: Severity | None, weights: Mapping[Severity, float]) -> float:
    """Clamp the noisy-OR risk into the band of the worst failing severity."""
    if worst is None:
        return 0.0
    floor = weights[worst] * 100
    position = _ORDER.index(worst)
    cap = 100.0 if position == 0 else weights[_ORDER[position - 1]] * 100 - 0.1
    return round(min(max(combined * 100, floor), cap), 1)


def _group_failures(failures: Sequence[Finding], weights: Mapping[Severity, float]) -> list[RiskIssue]:
    groups: dict[tuple, list[Finding]] = {}
    for finding in failures:
        if finding.call_id is not None:
            key: tuple = ("call", finding.turn_index, finding.call_id, finding.check)
        else:
            key = ("rule", finding.turn_index, finding.invariant_id)
        groups.setdefault(key, []).append(finding)
    issues = []
    for members in groups.values():
        severity = min((m.severity for m in members), key=_ORDER.index)
        action = max((m.action for m in members), key=_ACTION_RANK.__getitem__)
        ids = sorted({m.invariant_id for m in members})
        evidence = []
        for member in sorted(members, key=lambda m: m.invariant_id):
            if member.evidence not in evidence:
                evidence.append(member.evidence)
        issues.append(
            RiskIssue(
                invariant_ids=ids,
                check=members[0].check,
                severity=severity,
                action=action,
                turn_index=members[0].turn_index,
                call_id=members[0].call_id,
                evidence=evidence,
                weight=weights[severity],
            )
        )
    issues.sort(
        key=lambda i: (
            _ORDER.index(i.severity),
            i.turn_index if i.turn_index is not None else -1,
            i.invariant_ids,
        )
    )
    return issues


def _count(severities: Sequence[Severity]) -> dict[str, int]:
    return {s.value: sum(1 for x in severities if x is s) for s in _ORDER if s in severities}


def _where(issue: RiskIssue) -> str:
    parts = []
    if issue.turn_index is not None:
        parts.append(f"turn {issue.turn_index}")
    if issue.call_id:
        parts.append(f"call {issue.call_id}")
    return ", ".join(parts) or "session"


def score_findings(
    findings: Sequence[Finding],
    *,
    passed_count: int = 0,
    not_automated: int = 0,
    weights: Mapping[Severity, float] | None = None,
) -> RiskSummary:
    """Score findings. `passed_count` is the number of PASS evaluations
    (findings may omit PASS entries to stay small)."""
    w = validate_weights(weights if weights is not None else DEFAULT_WEIGHTS)
    failures = [f for f in findings if f.outcome is Outcome.FAIL]
    unknowns = [f for f in findings if f.outcome is Outcome.UNKNOWN]
    passes = passed_count or sum(1 for f in findings if f.outcome is Outcome.PASS)
    evaluated = passes + len(failures) + len(unknowns)

    issues = _group_failures(failures, w)
    survival = math.prod(1 - issue.weight for issue in issues) if issues else 1.0
    score = _band_score(1 - survival, issues[0].severity if issues else None, w)
    level: Level = issues[0].severity.value if issues else "none"  # type: ignore[assignment]

    if failures:
        status: Status = "FAIL"
    elif unknowns:
        status = "UNVERIFIED"
    elif passes:
        status = "PASS"
    else:
        status = "NO_EVIDENCE"

    serious_unknown = any(f.severity in (Severity.critical, Severity.high) for f in unknowns)
    if any(i.action is Action.block or i.severity is Severity.critical for i in issues):
        recommended: Recommendation = "block"
    elif any(i.action is Action.escalate for i in issues):
        recommended = "escalate"
    elif issues or serious_unknown:
        recommended = "review"
    else:
        recommended = "allow"

    summary = RiskSummary(
        score=score,
        level=level,
        status=status,
        recommended_action=recommended,
        issues=issues,
        issues_by_severity=_count([i.severity for i in issues]),
        unknown_by_severity=_count([f.severity for f in unknowns]),
        evaluated=evaluated,
        passed=passes,
        failed=len(failures),
        unknown=len(unknowns),
        coverage=round((passes + len(failures)) / evaluated, 3) if evaluated else None,
        not_automated=not_automated,
    )
    summary.explanation = _explain(summary, unknowns)
    return summary


def _explain(summary: RiskSummary, unknowns: Sequence[Finding]) -> list[str]:
    if summary.status == "NO_EVIDENCE":
        return ["No checks could be evaluated: there were no events to verify."]
    lines = [
        f"Risk {summary.score:g}/100 ({summary.level}); status {summary.status}; "
        f"recommended action: {summary.recommended_action}."
    ]
    if summary.issues:
        mix = ", ".join(f"{n} {sev}" for sev, n in summary.issues_by_severity.items())
        lines.append(f"{len(summary.issues)} distinct issue(s): {mix}.")
        top = summary.issues[0]
        lines.append(
            f"Most severe: {top.invariant_ids[0]} ({top.severity.value}, {_where(top)}): {top.evidence[0]}."
        )
        if summary.issues_by_severity.get("critical"):
            lines.append(
                f"A critical failure places the score in the critical band (from "
                f"{round(100 * DEFAULT_WEIGHTS[Severity.critical])}); {summary.passed} passing check(s) do not offset it."
            )
        elif summary.passed:
            lines.append(f"{summary.passed} passing check(s) do not offset failures.")
    if summary.unknown:
        ids = sorted({f.invariant_id for f in unknowns})
        shown = ", ".join(ids[:3]) + (f" and {len(ids) - 3} more" if len(ids) > 3 else "")
        lines.append(
            f"{summary.unknown} check(s) could not be decided for lack of evidence and are not "
            f"counted as violations: {shown}."
        )
    if summary.not_automated:
        lines.append(f"{summary.not_automated} advisory rule(s) are not machine-verified.")
    if summary.status == "PASS":
        lines.append(f"All {summary.passed} evaluated check(s) passed.")
    return lines
