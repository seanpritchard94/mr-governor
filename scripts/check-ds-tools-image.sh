#!/usr/bin/env bash
# Check a local ds-tools image the way the launcher (1.9) starts it:
#   - the launcher's environment (MRG_RUN_ID, MRG_TARGET, MRG_LAUNCH_OPTIONS,
#     MRG_RUN_STORE_ROOT), a dataset mounted read-only, the run store mounted
#     with the run's own results/ and checkpoints/ directories,
#   - HTTPS with a throwaway self-signed certificate (the kit serves nothing
#     else),
#   - its HEALTHCHECK reports healthy, even with proxy variables set,
#   - GET /healthz answers over HTTPS on the published port,
#   - the start-up load wrote nothing outside the run's own directories,
#   - it does not run as root, and it exits with code 0 on SIGTERM.
#
#   scripts/check-ds-tools-image.sh <image> [timeout-seconds]
set -euo pipefail

image=${1:?usage: scripts/check-ds-tools-image.sh <image> [timeout-seconds]}
timeout=${2:-120}
name="check-ds-tools-$$"
run_id="run-check"
dead_proxy=http://127.0.0.1:9
work=$(mktemp -d)

cleanup() {
  docker rm --force "$name" >/dev/null 2>&1 || true
  rm -rf "$work"
}
trap cleanup EXIT

fail() {
  echo "FAIL: $*" >&2
  docker logs "$name" >&2 || true
  exit 1
}

docker image inspect "$image" >/dev/null 2>&1 || fail "no local image $image (build it first)"
port=$(docker image inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$image" | sed -n 's/^MRG_MCP_PORT=//p')
[ -n "$port" ] || fail "$image does not set MRG_MCP_PORT"

mkdir -p "$work/certs" "$work/data" "$work/runstore/results/$run_id" "$work/runstore/checkpoints/$run_id"
openssl req -x509 -newkey rsa:2048 -nodes -days 1 -subj "/CN=ds-tools-$run_id" \
  -keyout "$work/certs/key.pem" -out "$work/certs/cert.pem" >/dev/null 2>&1
# The container runs as uid 10001: a throwaway key may be world-readable.
chmod 0644 "$work/certs/key.pem"
chmod -R a+rwX "$work/runstore"
printf 'id,x,target\n1,0.5,0\n2,1.5,1\n3,2.5,0\n4,3.5,1\n' > "$work/data/train.csv"
printf 'id\n5\n' > "$work/data/test.csv"

docker run --detach --pull never --name "$name" --publish "127.0.0.1::$port" \
  --mount "type=bind,source=$work/certs,target=/certs,readonly" \
  --mount "type=bind,source=$work/data,target=/data,readonly" \
  --mount "type=bind,source=$work/runstore,target=/runstore" \
  --env MRG_RUN_ID="$run_id" --env MRG_TARGET=ds-tools \
  --env MRG_LAUNCH_OPTIONS='{"data_path": "/data", "train_file": "train.csv"}' \
  --env MRG_RUN_STORE_ROOT=/runstore \
  --env MRG_MCP_TLS_CERT_FILE=/certs/cert.pem --env MRG_MCP_TLS_KEY_FILE=/certs/key.pem \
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
curl --fail --silent --show-error --max-time 5 --noproxy '*' --insecure \
  "https://127.0.0.1:${mapping##*:}/healthz" >/dev/null ||
  fail "$image is healthy inside the container but GET /healthz does not answer over HTTPS"
# Read the logs whole first: grep -q exits at the first match, and under
# pipefail the writer's SIGPIPE would fail the check.
logs=$(docker logs "$name" 2>&1)
grep --quiet --extended-regexp "Loaded [0-9]+ ledger entries from /data" <<<"$logs" ||
  fail "$image did not load the mounted dataset"

stray=$(find "$work/runstore" -mindepth 1 -not -path "$work/runstore/results*" -not -path "$work/runstore/checkpoints*")
[ -z "$stray" ] || fail "$image wrote outside the run's directories: $stray"

uid=$(docker exec "$name" id -u)
[ "$uid" != 0 ] || fail "$image runs as root"

docker stop --timeout 10 "$name" >/dev/null
code=$(docker inspect --format '{{.State.ExitCode}}' "$name")
[ "$code" = 0 ] || fail "$image exited with code $code on SIGTERM"

echo "OK: $image loaded its dataset, is healthy over HTTPS, runs as uid $uid and stops cleanly"
