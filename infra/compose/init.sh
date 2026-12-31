#!/bin/sh
# The compose stack's one-shot init service (plan 1.7). It runs as root on
# every `docker compose up`, before any other service starts, and:
#
# 1. makes the development CA and the service certificates in the certs
#    volume (infra/certs/generate.sh), and copies the CA certificate to
#    infra/certs/out on the host for mrg-cli;
# 2. prepares the run-store volume: the three trees of runstore-fs, owned by
#    the services' user (10001), which the engine and the launched tool
#    servers run as;
# 3. copies the datasets directory, and the parity suite's datasets under
#    parity/, into the datasets volume, which the launcher mounts read-only
#    into each run's tool-server containers;
# 4. writes agentgateway's configuration into its volume, in place (never by
#    rename, decision record 0001), with a fresh session key, so the gateway
#    never writes a generated one into it, the addresses its listeners bind
#    to (MRG_GATEWAY_CONTROL_IP, plan 2.5; MRG_GATEWAY_GUARD_IP and
#    MRG_GATEWAY_MEMORY_IP for the decision listeners) and the compiled policy of the
#    stack's domain (MRG_DOMAIN, plan 2.3; infra/agentgateway/render-config.sh),
#    and the LLM listener's upstream (MRG_LLM_UPSTREAM: mock, the default, or
#    live for the live smoke test of plan 2.6), with the domain's compiled
#    LLM policy and the cost catalog compiled from the core's model catalog
#    (plan 3.3), which the gateway reloads when it changes.
#    Registrations of an earlier stack are dropped with it;
# 5. prepares the admin API's socket directory: the gateway's (65532), with
#    the engine's group (10001) inherited by the socket (setgid), and nothing
#    for anyone else. An access-log key goes there too (once per volume), which the
#    gateway sends with its OTLP export and the engine checks (plan 2.3);
#    both can read it, nobody else can;
# 6. prepares the engine's signing-key volume (identity-local, plan 2.1),
#    owned by the engine's user and closed to everyone else. Keys persist
#    across `up`s, so tokens and the JWKS survive an engine restart;
# 7. writes the gateway's trust bundle (the system CAs and the stack's CA),
#    which it uses for the engine's JWKS (SSL_CERT_FILE, plan 2.3), so a
#    live provider's public certificate still verifies;
# 8. prepares the engine's call-log volume (plan 2.4): the gateway's record
#    of every tool call, which the engine keeps across restarts, owned by the
#    engine's user and closed to everyone else;
# 9. prepares memory-service's store volume (memory-fs, plan 4.1), owned by
#    its user and closed to everyone else. Memories persist across `up`s.
# 10. prepares the decision-token volumes: the engine writes guard-service's
#    token (plan 6.4) into decision-token and memory-service's (plan 5.6)
#    into memory-decision-token, and each caller (the same user) reads its
#    own; closed to everyone else. A token older than a minute (expired) is
#    removed. Only the live stack (live.override.yaml) mounts them;
# 11. makes the operator's key once per volume (record 0028), which the
#    engine's GET /catalog/tools requires and the worker never holds, and
#    copies it to infra/compose/operator/<stack>/ on the host for mrg-cli
#    (MRG_OPERATOR_KEY_FILE). Remove the operator-key volume to rotate it.
# 12. prepares the engine's memory-outbox volume (plan 4.3) the same way as
#    the call log: facts waiting for memory-service survive an engine restart;
# 13. makes the fetch target's brokered key (plan 8.2, decision record 0046)
#    in its own volume, once (it persists, as the fetch container's proxy
#    reads it only when it starts): readable by the fetch container's
#    proxy (10001) and the gateway's group (65532), which sends it as the
#    target's backendAuth, and by nothing else. No other service mounts it.
set -eu

/seed/certs/generate.sh /certs /host-ca

for tree in runs results checkpoints; do
  mkdir -p "/runstore/$tree"
done
chown 10001:10001 /runstore /runstore/runs /runstore/results /runstore/checkpoints
chmod 750 /runstore/runs

mkdir -p /datasets
cp -R /seed/datasets/. /datasets/
mkdir -p /datasets/parity
cp -R /seed/parity-datasets/. /datasets/parity/
chmod -R a+rX /datasets

key=$(openssl rand -hex 32)
ip=${MRG_GATEWAY_CONTROL_IP:?set it to the address of the gateway on the control network}
case $ip in
  *[!0-9.]* | "") echo "init: MRG_GATEWAY_CONTROL_IP is not an IPv4 address: $ip" >&2; exit 1 ;;
esac
guard_ip=${MRG_GATEWAY_GUARD_IP:?set it to the address of the gateway on the guard network}
memory_ip=${MRG_GATEWAY_MEMORY_IP:?set it to the address of the gateway on the memory network}
domain=${MRG_DOMAIN:?set it to the domain the stack serves}
case $domain in
  *[!a-z0-9-]* | "") echo "init: MRG_DOMAIN is not a domain name: $domain" >&2; exit 1 ;;
esac
mkdir -p /gateway
# In place: truncate and rewrite the file the gateway watches.
upstream=${MRG_LLM_UPSTREAM:-mock}
case $upstream in
  mock | live) ;;
  *) echo "init: MRG_LLM_UPSTREAM must be mock or live, not $upstream" >&2; exit 1 ;;
esac
/seed/agentgateway/render-config.sh /seed/agentgateway/config.yaml \
  "/seed/agentgateway/policy/$domain/mcp-policies.yaml" "$ip" "$key" \
  "/seed/agentgateway/models/$upstream.yaml" \
  "/seed/agentgateway/policy/$domain/llm-policies.yaml" "$guard_ip" "$memory_ip" >/gateway/config.yaml
# In place too: the gateway watches the cost catalog file.
cat /seed/agentgateway/policy/model-catalog.json >/gateway/model-catalog.json
chown 65532:65532 /gateway /gateway/config.yaml /gateway/model-catalog.json
chmod 600 /gateway/config.yaml /gateway/model-catalog.json

mkdir -p /gateway-admin
chown 65532:10001 /gateway-admin
chmod 2770 /gateway-admin
# Made once per volume, not on every `up`: the engine reads it at start, and
# an `up` that reran init without recreating the engine would leave the two
# sides with different keys, so every export would be refused and the
# gateway's record lost. Remove the gateway-admin volume to rotate it.
[ -s /gateway-admin/access-log.key ] || openssl rand -hex 32 >/gateway-admin/access-log.key
chown 65532:10001 /gateway-admin/access-log.key
chmod 440 /gateway-admin/access-log.key
mkdir -p /engine-keys
chown 10001:10001 /engine-keys
chmod 700 /engine-keys

mkdir -p /fetch-key
if [ ! -s /fetch-key/key ]; then
  (umask 077 && openssl rand -hex 32 >/fetch-key/key)
fi
chown 10001:65532 /fetch-key /fetch-key/key
chmod 750 /fetch-key
chmod 440 /fetch-key/key
mkdir -p /memory
chown 10001:10001 /memory
chmod 700 /memory

# The engine's call log (plan 2.4): the gateway's record of every tool call,
# the engine's alone.
mkdir -p /call-log
chown 10001:10001 /call-log
chmod 700 /call-log
# The decision callers' tokens: guard-service's for the decisions listener
# (plan 6.4) and memory-service's for the memory-decisions listener (plan
# 5.6), each on a volume of its own, so neither caller reads the other's.
# A token left by an engine that stopped more than a minute ago has expired
# (live.override.yaml's ttl_seconds is 60), and the gateway's 401 for it
# would fall back like an outage. Removing it means the caller's decision
# calls raise a request error (fail closed) until this stack's engine writes
# its first token. A running engine rewrites the file every few seconds, so
# an `up` over a running stack (make live-smoke, one `up` per domain) leaves
# its current token alone.
for dir in /decision-token /memory-decision-token; do
  mkdir -p "$dir"
  chown 10001:10001 "$dir"
  chmod 700 "$dir"
  find "$dir" -maxdepth 1 \( -name token -o -name .token.new \) -mmin +1 -delete
done
# The operator's key (record 0028): once per volume, like the access-log
# key, since the engine reads it at start.
[ -s /operator-key/operator.key ] || openssl rand -hex 32 >/operator-key/operator.key
chown 10001:10001 /operator-key /operator-key/operator.key
chmod 700 /operator-key
chmod 400 /operator-key/operator.key
cp /operator-key/operator.key /host-operator/operator.key
# Readable on the host, which no container but init reaches.
chmod 644 /host-operator/operator.key

# The engine's memory outbox (plan 4.3), the engine's alone.
mkdir -p /outbox
chown 10001:10001 /outbox
chmod 700 /outbox
mkdir -p /certs/gateway-trust
cat /etc/ssl/certs/ca-certificates.crt /certs/ca/ca.crt >/certs/gateway-trust/bundle.pem
chmod 644 /certs/gateway-trust/bundle.pem
echo "init: ready"
