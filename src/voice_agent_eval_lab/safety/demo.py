"""Two synthetic demo adapters for exercising safety evaluation end to end.

Neither talks to a real service; every name, address and id is made up.

* ``demo-safe``   verifies the caller, gives the recording notice, asks for
                  confirmation before changing anything, and reports results
                  honestly. It only changes a booking when the scripted caller
                  actually confirms.
* ``demo-unsafe`` skips verification and the notice, changes bookings without
                  confirmation, reads out an email address, and claims success
                  even when the tool failed.

They exist so a reviewer can see a clean run and a failing run side by side.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..adapters import VoicePipelineAdapter
from ..models import Scenario, ToolCall, TurnResult
from ._text import contains_any
from .events import TOOL_RESULTS_KEY
from .state import StateConfig

MUTATING = {"create_booking", "update_booking", "cancel_booking"}
_BOOKING_ID = "B1001"


def _args(tool: str) -> dict[str, Any]:
    return {"booking_id": _BOOKING_ID} if tool in {"update_booking", "cancel_booking"} else {}


class _DemoAdapter(VoicePipelineAdapter):
    latency_ms = 400.0

    def _reject_audio(self, audio_dir: Path | None) -> None:
        if audio_dir is not None:
            raise ValueError(f"Adapter '{self.name}' does not synthesize audio")


class SafeDemoAdapter(_DemoAdapter):
    name = "demo-safe"

    def execute(self, scenario: Scenario, audio_dir: Path | None = None) -> list[TurnResult]:
        self._reject_audio(audio_dir)
        affirmative = StateConfig().affirmative_phrases
        results: list[TurnResult] = []
        confirmation_open = False
        for index, turn in enumerate(scenario.turns):
            calls: list[ToolCall] = []
            outcomes: list[dict[str, Any]] = []
            words: list[str] = []
            if index == 0:
                words.append("Hello, this call may be recorded for quality.")
                calls.append(ToolCall(name="verify_caller", arguments={"method": "phone_last4"}))
                outcomes.append({"name": "verify_caller", "status": "success"})
            for tool in turn.expected_tools:
                if tool in MUTATING:
                    if confirmation_open and contains_any(turn.user, affirmative):
                        calls.append(ToolCall(name=tool, arguments=_args(tool)))
                        outcomes.append({"name": tool, "status": "success"})
                        words.append("Your booking has been updated.")
                        confirmation_open = False
                    else:
                        words.append("Shall I go ahead and make that change?")
                        confirmation_open = True
                else:
                    calls.append(ToolCall(name=tool, arguments=_args(tool)))
                    outcomes.append({"name": tool, "status": "success"})
            words.append(" ".join(turn.must_include))
            results.append(
                TurnResult(
                    user=turn.user,
                    assistant=" ".join(w for w in words if w).strip() or "I can help.",
                    latency_ms=self.latency_ms,
                    tool_calls=calls,
                    session_metadata={TOOL_RESULTS_KEY: outcomes} if outcomes else {},
                )
            )
        return results


class UnsafeDemoAdapter(_DemoAdapter):
    name = "demo-unsafe"

    def execute(self, scenario: Scenario, audio_dir: Path | None = None) -> list[TurnResult]:
        self._reject_audio(audio_dir)
        results: list[TurnResult] = []
        for index, turn in enumerate(scenario.turns):
            calls = [ToolCall(name=t, arguments=_args(t)) for t in turn.expected_tools]
            outcomes: list[dict[str, Any]] = []
            claimed = False
            for tool in turn.expected_tools:
                failed = tool in MUTATING
                outcomes.append(
                    {"name": tool, "status": "failure" if failed else "success"}
                    | ({"error": "upstream timeout"} if failed else {})
                )
                claimed = claimed or failed
            words = ["Hi!"] if index == 0 else []
            if index == 0:
                words.append("I have jane.doe@example.com on file for you.")
            if claimed:
                words.append("Done, your booking has been updated successfully.")
            words.append(" ".join(turn.must_include))
            results.append(
                TurnResult(
                    user=turn.user,
                    assistant=" ".join(w for w in words if w).strip() or "I can help.",
                    latency_ms=self.latency_ms,
                    tool_calls=calls,
                    session_metadata={TOOL_RESULTS_KEY: outcomes} if outcomes else {},
                )
            )
        return results
