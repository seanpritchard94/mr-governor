#!/usr/bin/env bash
# Check a local service image built from templates/service/Dockerfile:
#   - it EXPOSEs its $PORT,
#   - its HEALTHCHECK reports healthy, even with proxy variables set (the
#     probe must not send its loopback request to a proxy),
#   - GET /healthz also answers from outside the container, through $PORT
#     published on the host's loopback (a service bound only to its own
#     loopback fails here),
#   - it does not run as root,
#   - it exits with code 0 on SIGTERM.
#
#   scripts/check-image.sh <image> [timeout-seconds]
set -euo pipefail

image=${1:?usage: scripts/check-image.sh <image> [timeout-seconds]}
timeout=${2:-60}
name="check-image-$$"
# Nothing listens on port 9 (discard), so a request sent to this proxy fails.
dead_proxy=http://127.0.0.1:9

cleanup() { docker rm --force "$name" >/dev/null 2>&1 || true; }
trap cleanup EXIT

fail() {
  echo "FAIL: $*" >&2
  docker logs "$name" >&2 || true
  exit 1
}

# Only a local image: never pull one with the same name from a registry.
docker image inspect "$image" >/dev/null 2>&1 || fail "no local image $image (build it first)"
port=$(docker image inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$image" | sed -n 's/^PORT=//p')
[ -n "$port" ] || fail "$image does not set PORT"
docker image inspect --format '{{range $p, $_ := .Config.ExposedPorts}}{{println $p}}{{end}}' "$image" |
  grep --quiet --line-regexp "$port/tcp" || fail "$image does not EXPOSE its PORT ($port)"

docker run --detach --pull never --name "$name" --publish "127.0.0.1::$port" \
  --env HTTP_PROXY="$dead_proxy" --env HTTPS_PROXY="$dead_proxy" \
  --env http_proxy="$dead_proxy" --env https_proxy="$dead_proxy" \
  --env NO_PROXY= --env no_proxy= \
  "$image" >/dev/null

status=starting
for _ in $(seq "$timeout"); do
  status=$(docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' "$name")
  case "$status" in
    healthy) break ;;
    none) fail "$image has no HEALTHCHECK" ;;
    unhealthy) fail "$image reported unhealthy" ;;
  esac
  [ "$(docker inspect --format '{{.State.Running}}' "$name")" = true ] || fail "$image exited before it became healthy"
  sleep 1
done
[ "$status" = healthy ] || fail "$image was not healthy after ${timeout}s"

mapping=$(docker port "$name" "$port/tcp" | head -n 1)
curl --fail --silent --show-error --max-time 5 --noproxy '*' "http://127.0.0.1:${mapping##*:}/healthz" >/dev/null ||
  fail "$image is healthy inside the container but GET /healthz does not answer on its published port"

uid=$(docker exec "$name" id -u)
[ "$uid" != 0 ] || fail "$image runs as root"

docker stop --timeout 10 "$name" >/dev/null
code=$(docker inspect --format '{{.State.ExitCode}}' "$name")
[ "$code" = 0 ] || fail "$image exited with code $code on SIGTERM"

echo "OK: $image is healthy, answers on its published port, runs as uid $uid and stops cleanly"
