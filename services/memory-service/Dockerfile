# syntax=docker/dockerfile:1
#
# memory-service's image (plan 4.1). Build it from the repository root, so uv
# can install the service and its workspace dependencies from the lockfile:
#
#   make images PROJECTS=services/memory-service
#
# It serves MCP over HTTPS on $GOVERNOR_PORT (8443) when GOVERNOR_TLS__CERTFILE
# and GOVERNOR_TLS__KEYFILE name a certificate, and reports healthy while its
# own probe gets 200 from /healthz. It needs GOVERNOR_STORE (the memory store,
# for example the filesystem store on a volume), GOVERNOR_TOKENS (the
# engine's JWKS URL and issuer) and GOVERNOR_CLASSIFIER (G5's screening
# client; README.md). Presidio's spaCy model is part of the environment, and
# tldextract uses the public suffix list it ships, so the service needs no
# network beyond the engine's JWKS and guard-service.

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
    uv sync --locked --no-dev --no-editable --package governor-memory-service

FROM ${PYTHON_IMAGE}
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app
COPY --from=build /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GOVERNOR_PORT=8443 \
    TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS="" \
    TLDEXTRACT_CACHE=/tmp/tldextract
WORKDIR /app
USER 10001:10001
EXPOSE 8443
# Loading the spaCy model takes several seconds at start.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --start-interval=1s --retries=3 \
    CMD ["python", "-m", "governor_memory_service.healthcheck"]
CMD ["python", "-m", "governor_memory_service"]
