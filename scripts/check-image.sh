#!/usr/bin/env bash
# Check a service image built from templates/service/Dockerfile:
#   - its HEALTHCHECK reports healthy,
#   - GET /healthz also answers from outside the container, through the
#     published $PORT (a service bound only to its loopback fails here),
#   - it does not run as root,
#   - it exits with code 0 on SIGTERM.
#
#   scripts/check-image.sh <image> [timeout-seconds]
set -euo pipefail

image=${1:?usage: scripts/check-image.sh <image> [timeout-seconds]}
timeout=${2:-60}
name="check-image-$$"

cleanup() { docker rm --force "$name" >/dev/null 2>&1 || true; }
trap cleanup EXIT

fail() {
  echo "FAIL: $*" >&2
  docker logs "$name" >&2 || true
  exit 1
}

# --publish-all maps every EXPOSEd port to a free port on the host.
docker run --detach --publish-all --name "$name" "$image" >/dev/null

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

port=$(docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$name" | sed -n 's/^PORT=//p')
[ -n "$port" ] || fail "$image does not set PORT"
mapping=$(docker port "$name" "$port/tcp" 2>/dev/null | head -n 1) || true
[ -n "$mapping" ] || fail "$image does not EXPOSE its PORT ($port)"
curl --fail --silent --show-error --max-time 5 --noproxy '*' "http://127.0.0.1:${mapping##*:}/healthz" >/dev/null ||
  fail "$image is healthy inside the container but GET /healthz does not answer on its published port"

uid=$(docker exec "$name" id -u)
[ "$uid" != 0 ] || fail "$image runs as root"

docker stop --timeout 10 "$name" >/dev/null
code=$(docker inspect --format '{{.State.ExitCode}}' "$name")
[ "$code" = 0 ] || fail "$image exited with code $code on SIGTERM"

echo "OK: $image is healthy, answers on its published port, runs as uid $uid and stops cleanly"
