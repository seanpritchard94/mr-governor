#!/bin/bash
# Starts Caddy (the TLS front that checks the brokered key) and the fetch
# server on loopback, and stops the container as soon as either exits.
set -euo pipefail

key_file=${MRG_FETCH_KEY_FILE:?}
key=$(tr -d '\r\n' <"$key_file" 2>/dev/null || true)
# A blank or short key would let a near-empty bearer token through: refuse it.
if [ "${#key}" -lt 32 ]; then
  echo "mcp-fetch: no usable key at $key_file (32 characters at least)" >&2
  exit 1
fi

# The key reaches Caddy's environment only, never the server's.
MRG_FETCH_KEY=$key \
  caddy run --config /etc/mcp-fetch/Caddyfile --adapter caddyfile &
caddy_pid=$!

# MRG_FETCH_ARGS is split on spaces on purpose: it holds flags only.
# shellcheck disable=SC2086
HOST=127.0.0.1 PORT=3001 mcp-server-fetch --transport streamable-http --no-readability-js \
  $MRG_FETCH_ARGS &
fetch_pid=$!

trap 'kill -TERM "$caddy_pid" "$fetch_pid" 2>/dev/null || true' TERM INT
set +e
wait -n "$caddy_pid" "$fetch_pid"
status=$?
kill -TERM "$caddy_pid" "$fetch_pid" 2>/dev/null
wait
exit "$status"
