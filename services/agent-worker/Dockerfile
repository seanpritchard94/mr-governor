# syntax=docker/dockerfile:1
#
# Service image. Build it from the repository root, so uv can install the
# service and its workspace dependencies from the lockfile:
#
#   make images PROJECTS=services/agent-worker
#
# The final image holds only the service's virtual environment, runs as a
# non-root user, and reports healthy while GET /healthz on $PORT answers 200.
# The probe (governor_agent_worker.healthcheck) ignores HTTP(S)_PROXY and
# speaks HTTPS when GOVERNOR_TLS__CERTFILE is set.
#
# GOVERNOR_MODEL defaults to the Anthropic adapter pointed at the gateway's
# LLM listener (port 4443) for the reference runtime. The image has no CA for
# it: a deployment adds ca_bundle (the compose stack sets the stack's CA). GOVERNOR_RUNTIME
# selects the Pydantic AI runtime instead (plan 7.2), which takes the
# listener's address in its own settings and ignores GOVERNOR_MODEL. The image
# holds no provider key: the gateway attaches it. PYDANTIC_AI_NO_VERSION_CHECK
# keeps Pydantic AI from calling info.pydantic.dev (decision record 0003,
# "Worker egress").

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
# .dockerignore at the repository root admits only the workspace files and
# member projects, without local environments, caches or .env files. Other
# untracked files inside a project do reach this stage, so keep secrets
# outside the repository.
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --package governor-agent-worker

FROM ${PYTHON_IMAGE}
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app
COPY --from=build /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080
ENV GOVERNOR_PORT=${PORT} \
    PYDANTIC_AI_NO_VERSION_CHECK=1 \
    GOVERNOR_MODEL='{"adapter":"anthropic","options":{"base_url":"https://agentgateway:4443"}}'
WORKDIR /app
USER 10001:10001
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --start-interval=1s --retries=3 \
    CMD ["python", "-m", "governor_agent_worker.healthcheck"]
CMD ["python", "-m", "governor_agent_worker"]
