# Phoenix for mr-governor: the upstream non-root image, pinned by digest, with
# a health check, a data directory for the persistent volume and telemetry
# to Arize turned off. Build from this directory:
#   docker build -t mr-governor/phoenix:dev infra/phoenix
# Configuration (TLS certificate paths, project) is set by compose; see README.md.

FROM busybox:1.37.0@sha256:5b0da975d434fb4475a57a353c505122dffbe8b066b7414a3a4391e20bc41028 AS dirs
RUN mkdir -p /data && chown 65532:65532 /data

FROM arizephoenix/phoenix:version-23.3.0-nonroot@sha256:f1375228d1895e5f39b67966aad718450dd4beb791bf8bfcb2ddc92f50113786

# A named volume mounted here starts with this directory's owner, so the
# non-root server can write its SQLite database to it.
COPY --from=dirs --chown=65532:65532 /data /data
COPY --chown=65532:65532 healthcheck.py /opt/governor/healthcheck.py

ENV PHOENIX_WORKING_DIR=/data \
    PHOENIX_PORT=6006 \
    PHOENIX_TELEMETRY_ENABLED=false \
    PHOENIX_PROJECT_NAME=governor

EXPOSE 6006
VOLUME ["/data"]

HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --start-interval=1s --retries=3 \
    CMD ["/usr/bin/python3.13", "/opt/governor/healthcheck.py"]
