# infra/certs

The compose stack's local development certificate authority (CA), and one TLS certificate per service. Every hop between containers in mr-governor is HTTPS, verified against this CA, so the stack needs certificates before anything else starts.

**This CA is for local development only.** A real deployment brings its own certificates.

## Where it fits

This is infrastructure, not a Python project: one POSIX `sh` script, `generate.sh`, using `openssl`. The compose stack's one-shot `init` service runs it on every `up`, before any other service starts, writing into the `<MRG_STACK>-certs` volume (`mrg-certs` by default). Each service mounts only its own directory and `ca/`. See the [compose README](../compose/README.md#tls) for how the services use them.

Layout of the output:

```
ca/ca.crt                    the CA certificate, which every client trusts
private/ca.key               the CA key; no service mounts it
<service>/tls.crt, tls.key   that service's certificate and key
<service>/sans               the names the certificate was made for
```

The services are `engine`, `agent-worker`, `agentgateway`, `phoenix`, `mock-llm`, `guard-service`, `memory-service`, `mem0`, `tool-server`, `fetch` and `corpus-web`. Every launched tool server shares the `tool-server` certificate, for the fixed name `tool-server.mrg.internal`: the gateway verifies tool servers against that name, so the certificate does not depend on the run id. The engine's certificate also covers `localhost` and `127.0.0.1`, for `mrg` on the host.

With a second argument, the script also copies `ca.crt` to that directory. `init` uses this to put the CA at `infra/certs/out/ca.crt` (not tracked by git) on the host, which is what `MRG_CA_FILE` should point at for `mrg`.

## Using it

You normally never run it yourself: `make stack-up` does. To run it by hand:

```sh
infra/certs/generate.sh <out-dir> [<host-ca-dir>]
```

Its behavior:

- The CA is made once and kept. A CA that is missing or expires within a day is made again, and that invalidates every leaf.
- A leaf certificate is made again when it is missing, expires within a day, is not signed by the current CA, or was made for different names than the service list now gives.
- Keys are EC P-256. Each key is readable only by its service's user (the script `chown`s when it runs as root, as `init` does).
- The CA carries `keyUsage` `keyCertSign` (Python 3.14 refuses a CA without it), and each leaf carries the subject and authority key identifiers that Python's strict X.509 checks require.

Two environment variables change its defaults:

| Variable | Default | What it sets |
|---|---|---|
| `MRG_CERT_DAYS` | `825` | Validity of new certificates, in days. |
| `MRG_CERT_SERVICES` | the list above | The services, one per line, as `name\|owner uid\|subject alternative names`. |

## Extension points

- **Add a service** that needs a certificate: add a line to the `SERVICES` list in `generate.sh` (`name|uid|DNS:name`), then mount `certs` with `subpath: <name>` at the service's certificate path and the CA (`*ca-cert` in `compose.yaml`) for its clients.
- **Use your own CA or certificates:** mount your own files in place of the `certs` volume's subpaths. Phoenix and Mem0 can already run on their own with a certificate directory of your choosing (`PHOENIX_CERTS_DIR`, `MEM0_CERTS_DIR`).

## Tests

```sh
uv run pytest infra/tests/test_certs.py
```

The tests run the script and check every certificate with a strict TLS handshake, that no certificate covers another service, that the CA key stays private and the CA is copied for the host, and that a rerun keeps or remakes certificates as described above. They skip when `openssl` is not installed.
