FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY scenarios ./scenarios
COPY policies ./policies

RUN pip install --no-cache-dir .

ENV VOICE_EVAL_SCENARIO_DIR=/app/scenarios \
    VOICE_EVAL_POLICY_DIR=/app/policies \
    VOICE_EVAL_REPORT_DIR=/tmp/reports \
    PYTHONUNBUFFERED=1 \
    PORT=8000

EXPOSE 8000

# Render injects PORT (default 10000). Bind to that, not a fixed port.
CMD ["sh", "-c", "uvicorn voice_agent_eval_lab.api:app --host 0.0.0.0 --port ${PORT}"]
