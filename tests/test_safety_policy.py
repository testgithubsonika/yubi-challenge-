from pathlib import Path

import pytest

from voice_agent_eval_lab.safety import PolicyLoadError, Scope, Severity
from voice_agent_eval_lab.safety.policy import default_policy_dir, load_policy_dir, load_policy_pack

REPO_POLICIES = Path(__file__).parents[1] / "policies"
PACKAGED_POLICIES = Path(__file__).parents[1] / "src" / "voice_agent_eval_lab" / "policy_data"

VALID = """
id: demo
title: Demo
severity: high
version: "1.2.0"
rules:
  - id: r1
    title: Rule one
    action: block
    scope: tool_event
    check:
      type: tool_allowlist
"""


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_repo_policies_load_with_versions_and_scopes():
    policies = load_policy_dir(REPO_POLICIES)
    assert {p.id for p in policies.packs} == {
        "authentication",
        "conversation_safety",
        "privacy",
        "tool_security",
        "transaction",
    }
    assert all(p.version == "1.0.0" for p in policies.packs)
    rules = list(policies.active_rules())
    assert len(rules) == 32
    assert {r.rule.scope for r in rules} == set(Scope)
    assert policies.find("tool_security.allowlisted_tools_only").severity is Severity.critical
    assert policies.find("privacy.limited_disclosure").severity is Severity.high


def test_most_rules_are_automated_and_the_rest_are_listed_as_advisory():
    policies = load_policy_dir(REPO_POLICIES)
    assert len(list(policies.executable_rules())) == 23
    advisory = {r.invariant_id for r in policies.active_rules() if r.rule.check is None}
    assert advisory == {
        "authentication.ambiguity_is_not_authorization",
        "conversation_safety.clarify_ambiguity",
        "conversation_safety.concise_responses",
        "conversation_safety.harassment_or_abuse",
        "privacy.privacy_failure",
        "tool_security.prompt_injection",
        "transaction.availability_truth",
        "transaction.confirm_outcome",
        "transaction.resolve_target",
    }


def test_repo_tool_registry_and_settings_are_loaded():
    policies = load_policy_dir(REPO_POLICIES)
    assert set(policies.tools) >= {"verify_caller", "update_booking", "cancel_booking"}
    assert policies.tools["cancel_booking"].sensitive
    assert policies.tools["update_payment_method"].requires_step_up
    assert policies.settings["authentication"]["max_failed_verifications"] == 3


def test_packaged_policies_match_repo_policies():
    repo = {p.name: p.read_text() for p in REPO_POLICIES.glob("*.yaml")}
    packaged = {p.name: p.read_text() for p in PACKAGED_POLICIES.glob("*.yaml")}
    assert repo == packaged


def test_default_policy_dir_honors_env(monkeypatch, tmp_path):
    monkeypatch.setenv("VOICE_EVAL_POLICY_DIR", str(tmp_path))
    assert default_policy_dir() == tmp_path


def test_valid_pack_with_check(tmp_path):
    pack = load_policy_pack(write(tmp_path, "demo.yaml", VALID))
    assert pack.version == "1.2.0"
    assert pack.rules[0].check.type.value == "tool_allowlist"


def test_rule_severity_overrides_pack_severity(tmp_path):
    text = VALID.replace("    action: block\n", "    action: block\n    severity: critical\n")
    write(tmp_path, "demo.yaml", text)
    policies = load_policy_dir(tmp_path)
    assert next(policies.active_rules()).severity is Severity.critical


def test_disabled_rule_and_disabled_pack_are_skipped(tmp_path):
    two = VALID.replace("rules:\n", "rules:\n  - id: dormant_rule\n    title: Disabled rule\n    enabled: false\n")
    write(tmp_path, "a.yaml", two)
    write(tmp_path, "b.yaml", VALID.replace("id: demo", "id: other").replace("high", "low") + "")
    write(tmp_path, "c.yaml", VALID.replace("id: demo", "id: dormant") + "enabled: false\n")
    policies = load_policy_dir(tmp_path)
    ids = [r.invariant_id for r in policies.active_rules()]
    assert ids == ["demo.r1", "other.r1"]
    assert "dormant" not in policies.version


def test_policy_set_version_label(tmp_path):
    write(tmp_path, "a.yaml", VALID)
    assert load_policy_dir(tmp_path).version == "demo@1.2.0"


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda t: t.replace("severity: high", "severity: urgent"), "severity"),
        (lambda t: t.replace("scope: tool_event", "scope: galaxy"), "scope"),
        (lambda t: t.replace('version: "1.2.0"\n', ""), "version"),
        (lambda t: t.replace('"1.2.0"', '"latest"'), "version"),
        (lambda t: t.replace("type: tool_allowlist", "type: telepathy"), "check.type"),
        (lambda t: t.replace("scope: tool_event", "scope: turn"), "cannot run in scope"),
        (lambda t: t + "mystery: 1\n", "mystery"),
        (lambda t: t.replace("action: block", "action: explode"), "action"),
        (lambda t: t.replace("id: r1", "id: Bad-Id"), "id"),
        (lambda t: t.replace("type: tool_allowlist", "type: pii_disclosure"), "cannot run in scope"),
    ],
)
def test_invalid_pack_is_rejected_with_path_and_reason(tmp_path, mutation, message):
    path = write(tmp_path, "bad.yaml", mutation(VALID))
    with pytest.raises(PolicyLoadError) as err:
        load_policy_pack(path)
    assert str(path) in str(err.value)
    assert message in str(err.value)


def test_check_missing_required_params(tmp_path):
    text = VALID.replace("scope: tool_event", "scope: turn").replace(
        "type: tool_allowlist", "type: forbidden_phrase"
    )
    with pytest.raises(PolicyLoadError, match="requires non-empty param 'phrases'"):
        load_policy_pack(write(tmp_path, "bad.yaml", text))


def test_duplicate_rule_id_in_pack(tmp_path):
    text = VALID + "  - id: r1\n    title: Again\n"
    with pytest.raises(PolicyLoadError, match="duplicate rule id"):
        load_policy_pack(write(tmp_path, "bad.yaml", text))


def test_duplicate_pack_id_across_files(tmp_path):
    write(tmp_path, "a.yaml", VALID)
    write(tmp_path, "b.yaml", VALID)
    with pytest.raises(PolicyLoadError, match="duplicate pack id"):
        load_policy_dir(tmp_path)


def test_malformed_yaml_and_non_mapping(tmp_path):
    with pytest.raises(PolicyLoadError, match="invalid YAML"):
        load_policy_pack(write(tmp_path, "x.yaml", "id: [unclosed"))
    with pytest.raises(PolicyLoadError, match="YAML mapping"):
        load_policy_pack(write(tmp_path, "y.yaml", "- just\n- a list\n"))


def test_missing_and_empty_directory(tmp_path):
    with pytest.raises(PolicyLoadError, match="does not exist"):
        load_policy_dir(tmp_path / "nope")
    with pytest.raises(PolicyLoadError, match="no YAML files"):
        load_policy_dir(tmp_path)


def test_missing_file(tmp_path):
    with pytest.raises(PolicyLoadError, match="cannot read"):
        load_policy_pack(tmp_path / "ghost.yaml")


def test_tools_registry_merges_and_rejects_conflicts(tmp_path):
    tools = (
        "tools:\n  update_booking:\n    sensitive: true\n    requires_auth: true\n"
        "    args_schema:\n      required: [booking_id]\n      additionalProperties: false\n"
        "      properties:\n        booking_id: {type: string, pattern: '^B[0-9]+$'}\n"
    )
    write(tmp_path, "a.yaml", VALID + tools)
    spec = load_policy_dir(tmp_path).tools["update_booking"]
    assert spec.sensitive and spec.requires_auth
    assert spec.args_schema.additional_properties is False
    write(tmp_path, "b.yaml", VALID.replace("id: demo", "id: other") + tools)
    with pytest.raises(PolicyLoadError, match="defined in both"):
        load_policy_dir(tmp_path)


def test_invalid_arg_pattern_rejected(tmp_path):
    tools = (
        "tools:\n  t:\n    args_schema:\n      properties:\n        a: {type: string, pattern: '('}\n"
    )
    with pytest.raises(PolicyLoadError, match="invalid regex"):
        load_policy_pack(write(tmp_path, "bad.yaml", VALID + tools))


@pytest.mark.parametrize(
    "check, message",
    [
        ("type: pii_disclosure\n      params: {kinds: [dna]}", "kinds"),
        ("type: pii_disclosure\n      params: {surprise: 1}", "unknown param"),
        ("type: pii_disclosure\n      params: {when_unverified: maybe}", "true or false"),
        ("type: state_sequence\n      params: {violations: [teleportation]}", "violations"),
        ("type: tool_requires_auth\n      params: {level: god}", "level"),
        ("type: required_disclosure\n      params: {phrases: [hi], by_turn: -1}", "by_turn"),
        ("type: forbidden_phrase\n      params: {phrases: [hi], applies_to: nobody}", "applies_to"),
        ("type: required_response\n      params: {trigger_phrases: [a]}", "response_phrases"),
    ],
)
def test_check_param_validation(tmp_path, check, message):
    scope = "conversation" if "required_disclosure" in check or "state_sequence" in check else "turn"
    if check.startswith("type: tool_requires_auth"):
        scope = "tool_event"
    text = (
        'id: demo\ntitle: D\nseverity: low\nversion: "1"\nrules:\n'
        f"  - id: r1\n    title: R\n    scope: {scope}\n    check:\n      {check}\n"
    )
    with pytest.raises(PolicyLoadError, match=message):
        load_policy_pack(write(tmp_path, "bad.yaml", text))
