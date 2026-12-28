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
#    never writes a generated one into it. Registrations of an earlier stack
#    are dropped with it;
# 5. prepares the engine's signing-key volume (identity-local, plan 2.1),
#    owned by the engine's user and closed to everyone else. Keys persist
#    across `up`s, so tokens and the JWKS survive an engine restart.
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
mkdir -p /gateway
# In place: truncate and rewrite the file the gateway watches.
sed "s/@SESSION_KEY@/$key/" /seed/agentgateway/config.yaml >/gateway/config.yaml
chown 65532:65532 /gateway /gateway/config.yaml
chmod 600 /gateway/config.yaml
mkdir -p /engine-keys
chown 10001:10001 /engine-keys
chmod 700 /engine-keys
echo "init: ready"
