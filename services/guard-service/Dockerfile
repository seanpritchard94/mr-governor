# syntax=docker/dockerfile:1
#
# Service image. Build it from the repository root, so uv can install the
# service and its workspace dependencies from the lockfile:
#
#   make images PROJECTS=services/guard-service
#
# Presidio's spaCy model is part of the environment, and tldextract uses the
# public suffix list it ships, so no guard reaches the network.
#
# The final image holds only the service's virtual environment, runs as a
# non-root user, and reports healthy while GET /healthz on $PORT answers 2xx.
# The probe ignores any HTTP(S)_PROXY settings, which would send it to the
# proxy instead of the container's own loopback. A service that serves HTTPS
# overrides the HEALTHCHECK to match.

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
    uv sync --locked --no-dev --no-editable --package governor-guard-service

FROM ${PYTHON_IMAGE}
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app
COPY --from=build /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    GOVERNOR_PORT=8080 \
    TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS="" \
    TLDEXTRACT_CACHE=/tmp/tldextract
WORKDIR /app
USER 10001:10001
EXPOSE 8080 9443
# A chain with Presidio loads its spaCy model at start, which takes seconds.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --start-interval=1s --retries=3 \
    CMD ["python", "-m", "governor_guard_service.healthcheck"]
CMD ["python", "-m", "governor_guard_service"]
