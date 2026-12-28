#!/bin/sh
# The compose stack's local development CA and one certificate per service
# (plan 1.7). Run by the stack's one-shot `init` service, or by hand:
#
#   infra/certs/generate.sh <out-dir> [<host-ca-dir>]
#
# Layout under <out-dir> (each service mounts only its own directory and ca/):
#
#   ca/ca.crt                  the CA certificate (public)
#   private/ca.key             the CA key, which no service mounts
#   <service>/tls.crt, tls.key that service's certificate and key
#
# The CA is made once and kept; a missing or expired leaf (or one the CA did
# not sign) is made again. With <host-ca-dir>, ca.crt is also copied there, so
# mrg-cli on the host can verify the engine.
#
# The CA carries keyUsage keyCertSign (Python 3.14 refuses a CA without it,
# review queue 1.6 item 9), and every leaf carries the subject and authority
# key identifiers that Python's strict X.509 checks require.
#
# Services are "name|owner uid|subject alternative names". Launched tool
# servers share the "tool-server" certificate: agentgateway verifies them
# against the fixed name tool-server.mrg.internal (backendTLS.hostname), so
# the certificate does not depend on the run id in each container's alias.
set -eu

OUT=${1:?usage: generate.sh <out-dir> [<host-ca-dir>]}
HOST_CA_DIR=${2:-}
DAYS=${MRG_CERT_DAYS:-825}

SERVICES=${MRG_CERT_SERVICES:-"
engine|10001|DNS:engine,DNS:localhost,IP:127.0.0.1
agent-worker|10001|DNS:agent-worker
agentgateway|65532|DNS:agentgateway
phoenix|65532|DNS:phoenix,DNS:localhost,IP:127.0.0.1
mock-llm|10001|DNS:mock-llm
guard-service|10001|DNS:guard-service
memory-service|10001|DNS:memory-service
mem0|10001|DNS:mem0
tool-server|10001|DNS:tool-server.mrg.internal
fetch|10001|DNS:fetch
corpus-web|10001|DNS:corpus-web
"}

umask 077
mkdir -p "$OUT/ca" "$OUT/private"
chmod 755 "$OUT" "$OUT/ca"
chmod 700 "$OUT/private"

CA_CRT="$OUT/ca/ca.crt"
CA_KEY="$OUT/private/ca.key"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

if [ ! -s "$CA_CRT" ] || [ ! -s "$CA_KEY" ] || ! openssl x509 -checkend 86400 -noout -in "$CA_CRT" >/dev/null; then
  echo "certs: making the development CA"
  openssl req -x509 -new -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes \
    -keyout "$CA_KEY" -out "$CA_CRT" -days "$DAYS" -subj "/CN=mr-governor development CA" \
    -addext "basicConstraints=critical,CA:TRUE,pathlen:0" \
    -addext "keyUsage=critical,keyCertSign,cRLSign" \
    -addext "subjectKeyIdentifier=hash" 2>/dev/null
  # A new CA invalidates every leaf.
  for entry in $SERVICES; do rm -f "$OUT/${entry%%|*}/tls.crt"; done
fi
chmod 644 "$CA_CRT"

for entry in $SERVICES; do
  name=${entry%%|*}
  rest=${entry#*|}
  owner=${rest%%|*}
  sans=${rest#*|}
  dir="$OUT/$name"
  mkdir -p "$dir"
  if [ -s "$dir/tls.crt" ] && [ -s "$dir/tls.key" ] \
    && openssl verify -CAfile "$CA_CRT" "$dir/tls.crt" >/dev/null 2>&1 \
    && openssl x509 -checkend 86400 -noout -in "$dir/tls.crt" >/dev/null \
    && [ "$(cat "$dir/sans" 2>/dev/null)" = "$sans" ]; then
    continue
  fi
  echo "certs: making the certificate for $name ($sans)"
  # The old key is read-only; replace it rather than write through it.
  rm -f "$dir/tls.key" "$dir/tls.crt"
  cat >"$WORK/$name.ext" <<EOF
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature
extendedKeyUsage=serverAuth
subjectAltName=$sans
subjectKeyIdentifier=hash
authorityKeyIdentifier=keyid,issuer
EOF
  openssl req -new -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes \
    -keyout "$dir/tls.key" -out "$WORK/$name.csr" -subj "/CN=$name" 2>/dev/null
  openssl x509 -req -in "$WORK/$name.csr" -CA "$CA_CRT" -CAkey "$CA_KEY" -set_serial "0x$(openssl rand -hex 16)" \
    -out "$dir/tls.crt" -days "$DAYS" -extfile "$WORK/$name.ext" 2>/dev/null
  chmod 644 "$dir/tls.crt"
  chmod 400 "$dir/tls.key"
  # Only the service's own user may read its key. chown needs root, which the
  # init container is; run by hand as another user, the keys stay the caller's.
  if [ "$(id -u)" = 0 ]; then
    chown "$owner:$owner" "$dir/tls.key"
  fi
  # The names it was made for, so a changed service list makes it again.
  printf '%s\n' "$sans" >"$dir/sans"
  chmod 644 "$dir/sans"
  chmod 755 "$dir"
done

if [ -n "$HOST_CA_DIR" ]; then
  mkdir -p "$HOST_CA_DIR"
  cp "$CA_CRT" "$HOST_CA_DIR/ca.crt"
  chmod 644 "$HOST_CA_DIR/ca.crt"
fi
echo "certs: ready in $OUT"
