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
#    into each run's ds-tools container;
# 4. writes agentgateway's configuration into its volume, in place (never by
#    rename, decision record 0001), with a fresh session key, so the gateway
#    never writes a generated one into it, and the address its listeners bind
#    to (MRG_GATEWAY_CONTROL_IP, plan 2.5). Registrations of an earlier stack
#    are dropped with it;
# 5. prepares the admin API's socket directory: the gateway's (65532), with
#    the engine's group (10001) inherited by the socket (setgid), and nothing
#    for anyone else;
# 6. prepares the engine's signing-key volume (identity-local, plan 2.1),
#    owned by the engine's user and closed to everyone else. Keys persist
#    across `up`s, so tokens and the JWKS survive an engine restart;
# 7. prepares memory-service's store volume (memory-fs, plan 4.1), owned by
#    its user and closed to everyone else. Memories persist across `up`s.
# 8. makes the fetch target's brokered key (plan 8.2, decision record 0019)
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
mkdir -p /gateway
# In place: truncate and rewrite the file the gateway watches.
sed -e "s/@SESSION_KEY@/$key/" -e "s/@CONTROL_IP@/$ip/g" \
  /seed/agentgateway/config.yaml >/gateway/config.yaml
chown 65532:65532 /gateway /gateway/config.yaml
chmod 600 /gateway/config.yaml

mkdir -p /gateway-admin
chown 65532:10001 /gateway-admin
chmod 2770 /gateway-admin
mkdir -p /engine-keys
chown 10001:10001 /engine-keys
chmod 700 /engine-keys
mkdir -p /memory
chown 10001:10001 /memory
chmod 700 /memory

mkdir -p /fetch-key
if [ ! -s /fetch-key/key ]; then
  (umask 077 && openssl rand -hex 32 >/fetch-key/key)
fi
chown 10001:65532 /fetch-key /fetch-key/key
chmod 750 /fetch-key
chmod 440 /fetch-key/key
echo "init: ready"
