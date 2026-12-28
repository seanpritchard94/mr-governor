# syntax=docker/dockerfile:1
#
# The example domain's tool-server image, one container per run, started by
# the engine's launcher (plan 1.9). It serves ``notes`` or ``library`` (the
# research domain's server, plan 8.2), as MRG_TARGET says; ``library`` reads
# its corpus from the datasets mount (MRG_CORPUS_ROOT). Build it from the repository
# root, so uv can install the pack and its workspace dependencies from the
# lockfile:
#
#   make images PROJECTS=domains/example
#
# It serves MCP over HTTPS on $MRG_MCP_PORT (the kit's ServeSettings: mount a
# certificate and key and set MRG_MCP_TLS_CERT_FILE and MRG_MCP_TLS_KEY_FILE)
# and reports healthy while the kit's probe gets 200 from /healthz. The run
# comes from the launcher's variables (MRG_RUN_ID, MRG_TARGET,
# MRG_LAUNCH_OPTIONS with the topic and facts, and MRG_RUN_STORE_ROOT, where
# checkpoints go through runstore-fs; governor_example.server).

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
    uv sync --locked --no-dev --no-editable --package governor-example

FROM ${PYTHON_IMAGE}
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app
COPY --from=build /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MRG_MCP_PORT=8443
WORKDIR /app
USER 10001:10001
EXPOSE 8443
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --start-interval=1s --retries=3 \
    CMD ["python", "-m", "governor_mcp_kit.healthcheck"]
CMD ["python", "-m", "governor_example.server"]
