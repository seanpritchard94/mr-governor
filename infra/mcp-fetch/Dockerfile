# syntax=docker/dockerfile:1
#
# The MCP project's reference `fetch` server (mcp-server-fetch, MIT), the
# research domain's third-party target (plan 8.2, decision records 0018 and
# 0019). The server is installed unmodified from PyPI, pinned with hashes
# (requirements.txt, compiled from requirements.in by `uv pip compile
# --universal --generate-hashes`). What is ours is the container around it:
#
# - Caddy (the official image's binary, pinned by digest) terminates TLS on
#   8443 with the stack's certificate, refuses any request without the bearer
#   key the gateway's backendAuth sends (401), strips that key, and forwards
#   to the server on loopback. The server never sees the key.
# - The server serves streamable HTTP on 127.0.0.1:3001 only, with
#   --allowed-hosts and the other flags from MRG_FETCH_ARGS (compose sets
#   them).
#
# entrypoint.sh starts both and stops the container when either exits.
# Build it from this directory:
#
#   docker build -t mr-governor/mcp-fetch:dev infra/mcp-fetch

ARG PYTHON_IMAGE=python:3.14-slim-trixie@sha256:6d1ef73b35eb9aa9e2e268517bc82e2e8ec7a74dbac397b46c70b020331084d0
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.11.21
ARG CADDY_IMAGE=caddy:2.11.9-alpine@sha256:003a97808e781aa9f7e75cc2f43d34d461099031faf5e20faefb9f61126836f0

FROM ${UV_IMAGE} AS uv
FROM ${CADDY_IMAGE} AS caddy

FROM ${PYTHON_IMAGE} AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY requirements.txt /src/requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /app/.venv \
 && uv pip install --python /app/.venv/bin/python --require-hashes --no-deps -r /src/requirements.txt

FROM ${PYTHON_IMAGE}
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app
COPY --from=build /app/.venv /app/.venv
COPY --from=caddy /usr/bin/caddy /usr/local/bin/caddy
COPY Caddyfile /etc/mcp-fetch/Caddyfile
COPY entrypoint.sh healthcheck.py /usr/local/lib/mcp-fetch/
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    XDG_CONFIG_HOME=/tmp/caddy \
    XDG_DATA_HOME=/tmp/caddy \
    MRG_FETCH_KEY_FILE=/run/mcp-fetch/key \
    MRG_FETCH_ARGS=""
USER 10001:10001
EXPOSE 8443
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --start-interval=1s --retries=3 \
    CMD ["python", "/usr/local/lib/mcp-fetch/healthcheck.py"]
ENTRYPOINT ["/bin/bash", "/usr/local/lib/mcp-fetch/entrypoint.sh"]
