# agentgateway for the compose stack (plan 1.7): the release spikes S1 and S2
# tested (v1.8.1, pinned by digest), plus a static busybox for the health
# check, since the upstream image has no shell, curl or wget. Build it from
# this directory:
#
#   docker build -t mr-governor/agentgateway:dev infra/agentgateway
#
# The configuration is not baked in: compose mounts a writable config volume
# that the init service seeds from config.yaml (see README.md).

FROM busybox:1.37.0@sha256:5b0da975d434fb4475a57a353c505122dffbe8b066b7414a3a4391e20bc41028 AS busybox

FROM cr.agentgateway.dev/agentgateway:v1.8.1@sha256:d6298255637ec9712b02287d7eb097dc419dd2093b0946567714b51838b9b695
COPY --from=busybox /bin/busybox /usr/local/bin/busybox
# Ready once the configuration has loaded and the listeners are up.
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --start-interval=1s --retries=3 \
    CMD ["/usr/local/bin/busybox", "wget", "-q", "-O", "/dev/null", "http://127.0.0.1:15021/healthz/ready"]
# umask 007, so a Unix socket the gateway makes (the admin API's, plan 2.5)
# is open to its directory's group and closed to everyone else.
ENTRYPOINT ["/usr/local/bin/busybox", "sh", "-c", "umask 007 && exec /app/agentgateway \"$@\"", "agentgateway"]
CMD ["-f", "/gateway/config.yaml"]
