# infra/certs

The compose stack's local development CA and one certificate per service (plan 1.7), made by `generate.sh`, which the stack's `init` service runs on every `up` into the `mrg-certs` volume:

```
ca/ca.crt                    the CA certificate, which every client trusts
private/ca.key               the CA key; no service mounts it
<service>/tls.crt, tls.key   engine, agent-worker, agentgateway, phoenix, mock-llm, memory-service, mem0, tool-server
```

The CA is made once and kept; a leaf that is missing, expired or not signed by the CA is made again. Each key is readable only by its service's user. The CA carries `keyUsage` `keyCertSign` (Python 3.14 refuses a CA without it) and each leaf the key identifiers Python's strict checks require. `out/ca.crt` (not tracked) is the CA certificate copied to the host for `mrg-cli`.

This CA is for local development only. The script is plain POSIX `sh` and `openssl`; `infra/tests/test_certs.py` checks it with strict TLS handshakes.

Run it by hand with `infra/certs/generate.sh <out-dir> [<host-ca-dir>]`.
