# syntax=docker/dockerfile:1
#
# The ds-tools image (plan 1.2). Build it from the repository root, so uv can
# install the server and its workspace dependencies from the lockfile:
#
#   make images PROJECTS=domains/ds-tools
#
# It differs from the service template in four ways:
#
# - Layering (review queue, open finding 13). The third-party dependencies,
#   the ML stack's gigabyte, install in their own layer from the workspace's
#   manifests only, so a source change reinstalls just the workspace
#   packages. The uv cache mount keeps downloaded wheels between builds.
# - HTTPS. The kit serves HTTPS only (MRG_MCP_TLS_CERT_FILE and
#   MRG_MCP_TLS_KEY_FILE), so the HEALTHCHECK is the kit's probe, which reads
#   the same settings (`python -m governor_mcp_kit.healthcheck`). The
#   launcher (1.9) refuses an image without one.
# - Child jobs. Long fits run in a spawned child (decision record 0005):
#   bytecode is compiled (UV_COMPILE_BYTECODE, a child starts in about 1.2 s
#   instead of 3 s, record 0005), libgomp1 is installed for LightGBM and
#   XGBoost, and the build runs one child round trip (`child_probe.smoke()`)
#   in the final image, so a broken spawn fails the build, not a run.
# - The launcher sets MRG_RUN_ID, MRG_TARGET, MRG_LAUNCH_OPTIONS (JSON) and
#   MRG_RUN_STORE_ROOT (the run store's mount); see governor_ds_tools.settings.

ARG PYTHON_IMAGE=python:3.14-slim-trixie
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.11.21

FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE} AS base
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /src

# Only the files uv resolves from. This stage reruns on any change, but its
# output changes only with a manifest, so the dependency layer below stays
# cached.
FROM base AS manifests
COPY . /context
RUN mkdir /manifests \
 && cd /context \
 && find . \( -name pyproject.toml -o -name uv.lock -o -name .python-version \) -print0 \
  | tar --null --files-from=- --create --file=- | tar --extract --file=- --directory=/manifests

FROM base AS build
COPY --from=manifests /manifests/ ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --no-install-workspace --package governor-ds-tools
# .dockerignore at the repository root admits only the workspace files and
# member projects, without local environments, caches or .env files. Other
# untracked files inside a project do reach this stage, so keep secrets
# outside the repository.
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --package governor-ds-tools

FROM ${PYTHON_IMAGE}
RUN apt-get update \
 && apt-get install --yes --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app
COPY --from=build /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MRG_MCP_PORT=8443 \
    PORT=8443
WORKDIR /app
USER 10001:10001
# One child round trip, as the server's child jobs make them.
RUN python -c "from governor_mcp_kit import child_probe; print(f'child round trip: {child_probe.smoke():.2f}s')"
EXPOSE 8443
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --start-interval=2s --retries=3 \
    CMD ["python", "-m", "governor_mcp_kit.healthcheck"]
CMD ["python", "-m", "governor_ds_tools"]
