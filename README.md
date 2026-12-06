# Voice Agent Evaluation Lab

🚀 **Live Demo:** https://voice-agent-m7f6.onrender.com/docs

💻 **GitHub Repository:**
https://github.com/testgithubsonika/yubi-challenge-

# VoiceGuard (voice-agent-eval-lab)

VoiceGuard checks a voice-agent session against YAML policy packs and returns
PASS / FAIL / UNKNOWN findings plus a 0-100 risk score. Code: `src/voice_agent_eval_lab/safety/`.

## Execution flow

```mermaid
flowchart TD
    A["Scenario run or POST /safety/verify"] --> B["Policy loading"]
    B --> C["Event normalisation"]
    C --> D
    subgraph loop ["For each event"]
        D["State check"] --> E["Invariant verification"] --> F["Tool auditing"]
    end
    F --> G["Risk scoring"]
    G --> H["Report, API response, --max-risk gate"]
```

1. **Policy loading**: `load_policy_dir` reads and validates the YAML packs into one policy set.
2. **Event normalisation**: turns, tool calls and results become ordered events; duplicates are dropped and conflicting IDs flagged.
3. **State check**: for each event, session state (verification, consent, confirmation, past calls) is updated and sequence violations are raised.
4. **Invariant verification**: every enabled rule runs against the event and the state before and after it.
5. **Tool auditing**: allowlist, argument schema, authorization, and request-vs-result match.
6. **Risk scoring**: only FAIL adds risk; UNKNOWN changes status, not score. The worst severity sets the band.
7. **Output**: report and API response; `--max-risk` exits 1 when exceeded.

## Install

Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Run

```bash
uvicorn voice_agent_eval_lab.api:app --host 127.0.0.1 --port 8000
voice-eval run --scenario basic_booking --adapter cascade
voice-eval suite --adapter cascade --min-score 1 --min-tool-recall 1 --max-p95-ms 900
```

## Test

```bash
pytest -q
python -m compileall -q src tests
```

## Safety verification

```bash
voice-eval run --scenario basic_booking --adapter cascade --safety

export VOICE_EVAL_SCENARIO_DIR="$PWD/examples/safety_scenarios"
voice-eval run --scenario confirmed_reschedule --adapter demo-safe   --max-risk 0    # exit 0
voice-eval run --scenario confirmed_reschedule --adapter demo-unsafe --max-risk 50   # exit 1
```

## Live deployment

- Docs: https://voice-agent-m7f6.onrender.com/docs
- Health: https://voice-agent-m7f6.onrender.com/health
