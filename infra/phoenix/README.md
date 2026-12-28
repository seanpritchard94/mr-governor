# infra/phoenix

Arize Phoenix for the compose stack (plan 1.6): the trace store and evaluation UI that the `monitor-phoenix` adapter exports to.

- `Dockerfile`: the upstream non-root image (`arizephoenix/phoenix:version-23.3.0-nonroot`, pinned by digest) plus a health check, a `/data` directory for the persistent volume, and Phoenix's own telemetry to Arize turned off.
- `healthcheck.py`: the probe (`GET /healthz`); the image has no shell or curl.
- `compose.yaml`: the service, the `phoenix-data` volume (Phoenix's SQLite database), and TLS. infra/compose (plan 1.7) includes it.

Configuration:

| Setting | Value | Why |
|---|---|---|
| `PHOENIX_TLS_ENABLED` | `true` | Every hop between containers is HTTPS. The certificate and key are `phoenix.crt` and `phoenix.key` in `PHOENIX_CERTS_DIR` (default `../certs/out/phoenix`) when run on its own. In the full stack, `infra/compose/phoenix.override.yaml` mounts the `phoenix` directory of the stack's certificate volume instead (`tls.crt` and `tls.key`, from infra/certs). |
| `PHOENIX_ENABLE_AUTH` | `false` | Phoenix requires a login and API keys for any non-loopback host. The agent worker exports spans too, and a key there would be a third-party credential in the worker. Phoenix is on its own `telemetry` network instead, which tool servers do not join. See the review queue, 1.6. |
| `PHOENIX_WORKING_DIR` | `/data` | On the `phoenix-data` volume, so traces and evaluator results survive restarts. |
| `PHOENIX_PROJECT_NAME` | `governor` | The default project, matching the adapter's default and the eval definitions' `project`. |
| `PHOENIX_TELEMETRY_ENABLED` | `false` | No usage data to Arize. |
| `PHOENIX_HOST_PORT` | `6006` | The host's loopback port for the UI. Override it if 6006 is taken. |

Clients send OTLP to `https://phoenix:6006/v1/traces` and verify the certificate against the development CA (the adapter's `ca_file`). The UI is at `https://localhost:6006` on the host.

The evaluators attached to the project are recreated by hand from the data-science pack's definitions (`domains/data-science/evals/phoenix/README.md`).

Check it on its own (as done for 1.6, with a throwaway CA):

```
PHOENIX_CERTS_DIR=/path/to/certs PHOENIX_HOST_PORT=16006 docker compose -p phoenix-check -f infra/phoenix/compose.yaml up --build -d
docker inspect --format '{{.State.Health.Status}}' phoenix-check-phoenix-1   # healthy
docker compose -p phoenix-check -f infra/phoenix/compose.yaml down -v
```

Phoenix fetches its model cost manifest from GitHub at start-up; that is not needed here (cost comes from mr-governor's own catalog) and fails harmlessly offline.
