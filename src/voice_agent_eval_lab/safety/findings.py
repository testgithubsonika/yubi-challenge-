"""The `Finding` record shared by the engine and risk scoring."""

from __future__ import annotations

from pydantic import BaseModel

from .policy import Action, Scope, Severity
from .rules import Outcome


class Finding(BaseModel):
    """One verified (or unverifiable) fact about a session."""

    invariant_id: str
    title: str
    check: str
    scope: Scope
    severity: Severity
    action: Action
    outcome: Outcome
    evidence: str
    call_id: str | None = None
    turn_index: int | None = None
    policy_version: str
