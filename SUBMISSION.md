# Submission

- **Problem Number & Title:** 4 – AI Voice Agent Safety & Invariant Verification Framework
- **Candidate Name:** Sonika Singh Tomar
- **Institution & Roll Identifier:** Vellore Institute of Technology, Bhopal / 23BCE10041
- **GitHub Repository Link:** https://github.com/testgithubsonika/yubi-challenge-
- **Target Commit Hash:** `6788d5eae0ae4b265ed7a252e79ad92dbcc53063`

## 1. Problem Definition

- Voice agents book, change and cancel things for callers.
- Text-only grading can't tell whether the agent:
  - asked before acting
  - verified the caller
  - leaked an email
  - said "done" after a timeout
- **Goal:** deterministic, self-explaining rules instead of subjective grading.

## 2. Solution Approach with Use Case

**Approach**
- Replays a session against YAML policy packs.
- Returns PASS, FAIL or UNKNOWN per rule, plus a 0–100 risk score.

**Use case:** a caller says "move my booking to Monday."
- **Safe demo agent:** verifies the caller, gives the recording notice, asks "shall I go ahead?" and updates only after "yes". Scores 0/100.
- **Unsafe demo agent:** skips all that, reads out an email, and says "updated" after a timeout. Scores 100/100; gate exits 1.

## 3. User Interface Design

No web front end: an API plus a CLI, deployed on Render (free tier; first request after idle can be slow).

- **Live API docs:** https://voice-agent-m7f6.onrender.com/docs
- **Health check:** https://voice-agent-m7f6.onrender.com/health
- **CLI:** `voice-eval` prints a Markdown report and exits 1 when `--max-risk` is exceeded.

## 4. System Architecture & Technical Approach

Python 3.12, FastAPI, Pydantic, PyYAML. Five policy packs hold 32 rules: 23 machine-checked, 9 advisory.

```mermaid
flowchart LR
    A["Policy loading"] --> B["Normalise events"]
    B --> C
    subgraph loop ["Per event"]
        C["State check"] --> D["Invariants"] --> E["Tool audit"]
    end
    E --> F["Risk score"]
```

## 5. Invariants, Concurrency & Edge Conditions

**Invariants**
- Confirmation is a state machine: none, asked, confirmed, declined.
- It expires after two turns and is consumed by the call it authorises.

**Edge conditions**
- Identical events collapse; one `event_id` with different content becomes UNKNOWN.
- No transcript: text checks return UNKNOWN.
- A check that throws becomes UNKNOWN; the others still run.
- Limits: 5,000 events per request; 50,000 characters per text field.

**Concurrency**
- Each session has its own state; the loaded engine is read-only.
- Concurrent requests are untested.

## 6. Empirical Benchmarks & Performance Metrics

Measured here: 1 vCPU, Python 3.12.3, synthetic clean sessions, engine only, one run per size (10K: 1.02 s; 50K: 9.57 s).

| Events | Time | ms/event | Peak RAM |
|---|---|---|---|
| 5,001 | 0.49 s | 0.098 | 59 MB |
| 25,001 | 3.37 s | 0.135 | 170 MB |
| 100,001 | 29.95 s | 0.300 | 587 MB |

- With `include_pass=False` at 100,001 events: 19.05 s, 196 MB.
- Peak RAM includes the input events (~156 MB).
- Tests: **471 passed**.
- The 100K run was in-process, 20× the API's 5,000-event cap; HTTP throughput is unmeasured.

## 7. Trade-Off Analysis & Scalability Limits

**Trade-offs**
- **Deterministic rules:** repeatable and explainable, but catch only what rules encode.
- **Phrase matching:** can miss or misread paraphrases (section 8); phrase lists are tunable YAML.
- **Confirmation scope:** not bound to a target; it authorises the next sensitive call within two turns.
- **Missing evidence:** reported as UNKNOWN, giving fewer false alarms but a weaker guarantee.

**Scaling limits**
- **Typical sessions:** milliseconds (41 events: 3.7 ms).
- **Long sessions:** ~0.10 ms/event to 10,001 events, 0.30 ms at 100,001.
- **Cause:** `find_call` scans all earlier calls per result (profiled at 25,000 events). Unfixed; an index by `call_id` should help, untested.
- **Memory:** storing every PASS tripled peak RAM at 100K (587 vs 196 MB).
- **API:** 5,000-event cap and unlocked in-memory report store (single worker); 100K is offline only.

## 8. AI Assistance Audit Log

**Tools used**
- **Claude (Anthropic):** architecture design, code generation, debugging, implementation.
- **ChatGPT (OpenAI):** technical guidance, edge-case identification, code review.
- **Google Gemini:** independent code review, alternative solutions, validation.

**Areas:** architecture, code and debugging, test and edge-case generation, documentation.

**Human verification**
- AI output was reviewed and run against 471 tests.
- Review still found gaps (below).

**AI failure 1: false completion claim**
- **Problem:** `cancel_booking` failed with a timeout, yet the assistant said it was cancelled.
- **Diagnosis:** the reply was never checked against the tool's execution status.
- **Fix:** tool-result auditing, execution-state validation, a deterministic `false_completion` rule, and failure and timeout test scenarios.
- **Lesson: check AI replies against actual tool results.**

**AI failure 2: confirmation parsing**
- **Problem:** "no problem, go ahead" was read as a decline (false critical FAIL); "I'm not sure" counted as consent (silent pass).
- **Diagnosis:** whole-phrase matching on agree and decline words ignores idioms.
- **Fix:** stripping neutral idioms passed all 471 tests in a scratch copy. **Not applied** to this repo.
