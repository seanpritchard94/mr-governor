# syntax=docker/dockerfile:1
#
# The Mem0 server for memory-service (plan 4.5; decision record 0029): Mem0
# 2.2.1's library behind the part of its REST API the memory-mem0 adapter
# uses, with FastEmbed as a local embedder, Qdrant's embedded mode on /data
# and no LLM. Build it from the repository root, so uv can install the
# server from the lockfile:
#
#   docker build -f infra/mem0/Dockerfile -t mr-governor/mem0:dev .
#
# It serves HTTPS on 8443 when GOVERNOR_TLS__CERTFILE and
# GOVERNOR_TLS__KEYFILE name a certificate. The embedding models are fetched
# here, at build time, so the container needs no network: HF_HUB_OFFLINE
# makes a missing model an error instead of a download. Mem0's telemetry is
# off, and the server refuses to start if it is on.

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
    uv sync --locked --no-dev --no-editable --package governor-memory-mem0 --extra server
# The dense model the server embeds with (settings.DEFAULT_EMBEDDER) and the
# BM25 encoder Mem0's Qdrant store uses for keyword scoring.
ENV FASTEMBED_CACHE_PATH=/opt/fastembed
RUN /app/.venv/bin/python -c "from fastembed import SparseTextEmbedding, TextEmbedding; \
TextEmbedding('BAAI/bge-small-en-v1.5'); SparseTextEmbedding('Qdrant/bm25')" \
 && chmod -R a+rX /opt/fastembed

FROM ${PYTHON_IMAGE}
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app \
 && mkdir /data && chown 10001:10001 /data
COPY --from=build /app/.venv /app/.venv
COPY --from=build /opt/fastembed /opt/fastembed
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GOVERNOR_PORT=8443 \
    GOVERNOR_DATA_DIR=/data \
    MEM0_TELEMETRY=false \
    MEM0_DIR=/data/.mem0 \
    FASTEMBED_CACHE_PATH=/opt/fastembed \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1
WORKDIR /app
USER 10001:10001
VOLUME ["/data"]
EXPOSE 8443
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --start-interval=1s --retries=3 \
    CMD ["python", "-m", "governor_memory_mem0.server.healthcheck"]
CMD ["python", "-m", "governor_memory_mem0.server"]
