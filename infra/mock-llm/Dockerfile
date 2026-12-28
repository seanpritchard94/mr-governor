# syntax=docker/dockerfile:1
#
# The compose stack's mock LLM provider (plans 1.7 and 3.6): Anthropic's
# Messages API and OpenAI's Chat Completions API, answered from a script
# (governor_testkit.mock_llm). agentgateway's LLM listener forwards to it with
# dummy provider keys, so no real key and no network access are needed. Build
# it from the repository root:
#
#   docker build -f infra/mock-llm/Dockerfile -t mr-governor/mock-llm:dev .
#
# It serves HTTPS on 8443 (the certificate comes from infra/certs) and the
# plain-HTTP control API on 8080, which compose publishes on the host's
# loopback only.

ARG PYTHON_IMAGE=python:3.14-slim-trixie
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.11.21

FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE} AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /src
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --package governor-testkit

FROM ${PYTHON_IMAGE}
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app
COPY --from=build /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app
USER 10001:10001
EXPOSE 8443 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --start-interval=1s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://127.0.0.1:8080/healthz', timeout=3)"]
CMD ["python", "-m", "governor_testkit.mock_llm"]
