#!/usr/bin/env bash
# Start a service image, wait for its HEALTHCHECK to report healthy, check that
# it runs as a non-root user, then stop it and check that it exits cleanly.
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

docker run --detach --name "$name" "$image" >/dev/null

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

uid=$(docker exec "$name" id -u)
[ "$uid" != 0 ] || fail "$image runs as root"

docker stop --timeout 10 "$name" >/dev/null
code=$(docker inspect --format '{{.State.ExitCode}}' "$name")
[ "$code" = 0 ] || fail "$image exited with code $code on SIGTERM"

echo "OK: $image is healthy, runs as uid $uid and stops cleanly"
