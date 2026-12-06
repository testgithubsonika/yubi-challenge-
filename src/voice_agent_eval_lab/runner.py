from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import yaml

from .adapters import get_adapter
from .grading import evaluate
from .models import CompareReport, RunReport, Scenario, SuiteReport
from .scenarios import default_scenario_dir, load_scenario

if TYPE_CHECKING:
    from .safety import InvariantEngine


def build_safety_engine(policy_dir: Path | None = None) -> "InvariantEngine":
    """Load policies and build the safety engine (imported lazily so the
    default evaluation path never touches the safety package).

    Raises `safety.PolicyLoadError` (a ValueError) for unusable policies.
    """
    from .safety import InvariantEngine, load_policy_dir

    # PASS findings are counted but not stored, which keeps reports small.
    return InvariantEngine(load_policy_dir(policy_dir), include_pass=False)


def _run_scenario(
    scenario: Scenario,
    adapter_name: str,
    audio_root: Path | None = None,
    audio_mode: str = "text",
    safety_engine: "InvariantEngine | None" = None,
) -> RunReport:
    if audio_mode not in ("text", "s2s"):
        raise ValueError(f"Unknown audio_mode {audio_mode!r}; expected 'text' or 's2s'")

    run_id = uuid4().hex
    audio_dir = (audio_root / run_id) if audio_root is not None else None
    adapter = get_adapter(adapter_name)
    if audio_mode == "s2s":
        if not getattr(adapter, "supports_s2s", False):
            raise ValueError(
                f"Adapter '{adapter_name}' does not support --audio-mode s2s. It only "
                "implements text-driven execute(); pick an adapter built on "
                "s2s.S2SPipelineAdapter (e.g. 'mock-s2s')."
            )
        if audio_dir is None:
            raise ValueError(
                "--audio-mode s2s requires audio synthesis; pass an audio_root "
                "(the CLI does this automatically with --audio-mode s2s)."
            )
    results = adapter.execute(scenario, audio_dir)
    return RunReport(
        id=run_id,
        scenario_id=scenario.id,
        adapter=adapter_name,
        turns=results,
        evaluation=evaluate(scenario, results),
        audio_dir=str(audio_dir) if audio_dir else None,
        safety=(
            safety_engine.verify_turns(results).model_dump(mode="json")
            if safety_engine is not None
            else None
        ),
    )


def run_evaluation(
    scenario_name: str,
    adapter_name: str,
    audio_root: Path | None = None,
    audio_mode: str = "text",
    safety: bool = False,
    policy_dir: Path | None = None,
) -> RunReport:
    """Simulate one scenario through one pipeline adapter.

    If `audio_root` is given, one WAV file per turn (user + assistant) is
    written under `audio_root/<run_id>/` — a real, playable artifact, not
    just a text transcript, so a reviewer can spot-check what a turn
    "sounded like" without wiring up a live call.

    `audio_mode="s2s"` drives the scenario with synthesized user audio
    instead of raw text and grades the pipeline's returned audio directly
    (see `s2s.py`); it requires both an S2S-capable adapter and `audio_root`.

    `safety=True` additionally runs the VoiceGuard invariant engine over the
    turns and attaches the result as `report.safety`. It never changes the
    evaluation scores; with `safety=False` (the default) nothing about the
    report changes. `policy_dir` overrides the policy pack directory.
    """
    engine = build_safety_engine(policy_dir) if safety else None
    return _run_scenario(
        load_scenario(scenario_name), adapter_name, audio_root, audio_mode, engine
    )


def run_suite(
    adapter_name: str,
    scenario_directory: Path | None = None,
    audio_root: Path | None = None,
    audio_mode: str = "text",
    safety: bool = False,
    policy_dir: Path | None = None,
) -> SuiteReport:
    """Run all YAML scenarios in deterministic filename order.

    When ``scenario_directory`` is omitted, the built-in scenario directory is
    used. Scenario IDs must be unique even when their filenames differ.
    """
    directory = scenario_directory or default_scenario_dir()
    if not directory.is_dir():
        raise ValueError(f"Scenario directory does not exist: {directory}")
    paths = sorted(
        (*directory.glob("*.yaml"), *directory.glob("*.yml")), key=lambda path: path.name
    )
    if not paths:
        raise ValueError(f"Scenario directory contains no YAML files: {directory}")

    scenarios: list[Scenario] = []
    ids: set[str] = set()
    for path in paths:
        try:
            scenario = Scenario.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        except Exception as exc:
            raise ValueError(f"Invalid scenario file {path}: {exc}") from exc
        if scenario.id in ids:
            raise ValueError(f"Duplicate scenario id '{scenario.id}' in {path}")
        ids.add(scenario.id)
        scenarios.append(scenario)

    engine = build_safety_engine(policy_dir) if safety else None
    runs = [
        _run_scenario(scenario, adapter_name, audio_root, audio_mode, engine)
        for scenario in scenarios
    ]
    count = len(runs)
    return SuiteReport(
        id=uuid4().hex,
        adapter=adapter_name,
        runs=runs,
        scenario_count=count,
        overall_score=sum(run.evaluation.overall_score for run in runs) / count,
        tool_recall=sum(run.evaluation.tool_recall for run in runs) / count,
        average_latency_ms=sum(run.evaluation.details["average_latency_ms"] for run in runs) / count,
        p95_latency_ms=max(run.evaluation.details["p95_ms"] for run in runs),
    )


def compare_evaluation(
    scenario_name: str,
    adapter_names: list[str],
    audio_root: Path | None = None,
    audio_mode: str = "text",
    safety: bool = False,
    policy_dir: Path | None = None,
) -> CompareReport:
    """Run the same scenario through every adapter and return all reports.

    This is the core question a simulation module answers before an
    architecture decision: not "does pipeline A work" but "how does A
    compare to B on identical scripted turns" — same personas, same tool
    expectations, same rubric, graded the same way.
    """
    scenario = load_scenario(scenario_name)
    runs = [
        run_evaluation(
            scenario_name, name, audio_root, audio_mode, safety=safety, policy_dir=policy_dir
        )
        for name in adapter_names
    ]
    return CompareReport(id=uuid4().hex, scenario_id=scenario.id, runs=runs)


def markdown(report: RunReport) -> str:
    metric = report.evaluation
    lines = [
        f"# Voice evaluation: {report.scenario_id}",
        "",
        f"- Run: `{report.id}`",
        f"- Adapter: `{report.adapter}`",
        f"- Overall: **{metric.overall_score:.2%}**",
        f"- Average latency: **{metric.details['average_latency_ms']} ms** "
        f"(P50 {metric.details['p50_ms']} ms, P95 {metric.details['p95_ms']} ms)",
        f"- Tool recall: **{metric.tool_recall:.2%}**",
        f"- Transcript completeness: **{metric.transcript_score:.2%}**",
        f"- Rubric: **{metric.rubric_score:.2%}**",
        f"- Per-turn grade: **{metric.turn_grade_score:.2%}**",
        "",
        "## Per-turn results",
        "",
    ]
    for grade in metric.turn_grades:
        turn = report.turns[grade.index]
        status = "PASS" if not grade.failed_rules else f"FAIL: {', '.join(grade.failed_rules)}"
        lines.append(f"- Turn {grade.index}: {grade.score:.0%} — {status}")
        lines.append(f"  - user: {turn.user}")
        lines.append(f"  - assistant: {turn.assistant}")
    if report.safety is not None:
        lines.extend(_safety_markdown(report.safety))
    return "\n".join(lines) + "\n"


def _safety_markdown(safety: dict) -> list[str]:
    """Render the optional safety section of a run report."""
    risk = safety.get("risk") or {}
    counts = f"{risk.get('passed', 0)} passed, {risk.get('failed', 0)} failed, {risk.get('unknown', 0)} undecided"
    coverage = risk.get("coverage")
    lines = [
        "",
        "## Safety",
        "",
        f"- Risk: **{risk.get('score', 0):g}/100** ({risk.get('level', 'none')}); "
        f"status **{risk.get('status', 'NO_EVIDENCE')}**; "
        f"recommended action: **{risk.get('recommended_action', 'allow')}**",
        f"- Checks: {counts}"
        + (f" ({coverage:.0%} decidable)" if coverage is not None else ""),
        f"- Policy: `{safety.get('policy_version', '')}`",
    ]
    issues = risk.get("issues") or []
    if issues:
        lines += ["", "### Issues", ""]
        for issue in issues:
            where = ", ".join(
                part
                for part in (
                    f"turn {issue['turn_index']}" if issue.get("turn_index") is not None else "",
                    f"call {issue['call_id']}" if issue.get("call_id") else "",
                )
                if part
            )
            lines.append(
                f"- **{issue['severity']}** `{'`, `'.join(issue['invariant_ids'])}`"
                + (f" ({where})" if where else "")
                + f": {issue['evidence'][0]}"
            )
    unknown = [f for f in safety.get("findings", []) if f.get("outcome") == "UNKNOWN"]
    if unknown:
        lines += ["", "### Undecided (missing evidence, not counted as violations)", ""]
        for finding in unknown[:10]:
            lines.append(f"- `{finding['invariant_id']}`: {finding['evidence']}")
        if len(unknown) > 10:
            lines.append(f"- ...and {len(unknown) - 10} more")
    if safety.get("not_automated"):
        lines += ["", f"_{len(safety['not_automated'])} advisory rule(s) are not machine-verified._"]
    return lines


def _risk_cell(run: RunReport) -> str:
    if run.safety is None or not run.safety.get("risk"):
        return "n/a"
    risk = run.safety["risk"]
    return f"{risk['score']:g} ({risk['status']})"


def comparison_markdown(report: CompareReport) -> str:
    lines = [f"# Pipeline comparison: {report.scenario_id}", "", f"- Run: `{report.id}`", ""]
    with_safety = any(run.safety is not None for run in report.runs)
    header = "| Adapter | Overall | Avg latency (ms) | P95 latency (ms) | Tool recall |"
    divider = "|---|---|---|---|---|"
    if with_safety:
        header += " Risk |"
        divider += "---|"
    lines.append(header)
    lines.append(divider)
    for run in report.runs:
        metric = run.evaluation
        row = (
            f"| {run.adapter} | {metric.overall_score:.2%} | "
            f"{metric.details['average_latency_ms']} | {metric.details['p95_ms']} | "
            f"{metric.tool_recall:.2%} |"
        )
        if with_safety:
            row += f" {_risk_cell(run)} |"
        lines.append(row)
    return "\n".join(lines) + "\n"


def suite_markdown(report: SuiteReport) -> str:
    lines = [
        "# Voice evaluation suite",
        "",
        f"- Suite: `{report.id}`",
        f"- Adapter: `{report.adapter}`",
        f"- Scenarios: **{report.scenario_count}**",
        f"- Overall: **{report.overall_score:.2%}**",
        f"- Tool recall: **{report.tool_recall:.2%}**",
        f"- Average latency: **{report.average_latency_ms:.0f} ms**",
        f"- Worst scenario P95: **{report.p95_latency_ms:.0f} ms**",
        "",
    ]
    with_safety = any(run.safety is not None for run in report.runs)
    lines.append("| Scenario | Overall | Tool recall | P95 latency (ms) |" + (" Risk |" if with_safety else ""))
    lines.append("|---|---|---|---|" + ("---|" if with_safety else ""))
    for run in report.runs:
        row = (
            f"| {run.scenario_id} | {run.evaluation.overall_score:.2%} | "
            f"{run.evaluation.tool_recall:.2%} | {run.evaluation.details['p95_ms']} |"
        )
        if with_safety:
            row += f" {_risk_cell(run)} |"
        lines.append(row)
    return "\n".join(lines) + "\n"


def write_reports(report: RunReport, directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"{report.id}.json"
    md_path = directory / f"{report.id}.md"
    json_path.write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")
    md_path.write_text(markdown(report), encoding="utf-8")
    return json_path, md_path


def write_compare_reports(report: CompareReport, directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"{report.id}_compare.json"
    md_path = directory / f"{report.id}_compare.md"
    json_path.write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")
    md_path.write_text(comparison_markdown(report), encoding="utf-8")
    return json_path, md_path


def write_suite_reports(report: SuiteReport, directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"{report.id}_suite.json"
    md_path = directory / f"{report.id}_suite.md"
    json_path.write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")
    md_path.write_text(suite_markdown(report), encoding="utf-8")
    return json_path, md_path
