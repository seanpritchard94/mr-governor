# infra/phoenix

[Arize Phoenix](https://arize.com/docs/phoenix) for the compose stack: the trace store and evaluation UI. Every run, phase visit, model call and tool call becomes a span here, and each domain's evaluations score runs from those spans.

## Where it fits

This is infrastructure, not a Python project: the upstream Phoenix image with a health check and fixed settings. It runs as the `phoenix` service in the [compose stack](../compose/README.md), which includes this directory's `compose.yaml` together with `infra/compose/phoenix.override.yaml`.

- **Who sends to it:** the engine and the agent-worker, through the `monitor-phoenix` adapter (`governor.monitor` entry point `phoenix`, `adapters/monitor-phoenix`); agentgateway, which exports its own spans; and guard-service, which records each guard verdict as a span event.
- **Networks:** the engine, worker and gateway reach it on the internal `telemetry` network, and guard-service on `guard-telemetry`, a network of their own. Tool servers join neither, so they cannot read, forge or change traces.
- **The host** reaches the UI at `https://localhost:6006`, on the loopback only.

Spans are telemetry, not the audit record: the audit record comes from the gateway's access log.

## Using it

Open `https://localhost:6006` once the stack is up. Clients send OTLP over HTTPS to `https://phoenix:6006/v1/traces` and verify the certificate against the development CA (the adapter's `ca_file` option). The UI, the REST API and OTLP share port 6006.

| Setting | Value | Why |
|---|---|---|
| `PHOENIX_TLS_ENABLED` | `true` | Every hop between containers is HTTPS. On its own, the certificate and key are `phoenix.crt` and `phoenix.key` in `PHOENIX_CERTS_DIR` (default `../certs/out/phoenix`). In the stack, the override mounts the `phoenix` directory of the stack's certificate volume instead (`tls.crt` and `tls.key`, from [`infra/certs`](../certs/README.md)). |
| `PHOENIX_ENABLE_AUTH` | `false` | Phoenix requires a login and API keys for any non-loopback host. The agent worker exports spans too, and a key there would be a third-party credential in the worker, which the design forbids. The network rules above protect it instead (review queue, 1.6). |
| `PHOENIX_WORKING_DIR` | `/data` | On the `phoenix-data` volume (Phoenix's SQLite database), so traces and evaluator results survive restarts. |
| `PHOENIX_PROJECT_NAME` | `governor` | The default project, matching the adapter's default `project_name` and the eval definitions' `project`. |
| `PHOENIX_TELEMETRY_ENABLED` | `false` | No usage data to Arize. |
| `PHOENIX_HOST_PORT` | `6006` | The host's loopback port. Override it if 6006 is taken. |

The files:

- `Dockerfile`: the upstream non-root image (`arizephoenix/phoenix:version-23.3.0-nonroot`, pinned by digest), a `/data` directory owned by Phoenix's user for the volume, the working directory, port, telemetry and project settings, and the health check. TLS, auth and the certificate paths are set in `compose.yaml`, not the image, so a bare `docker run` of the image serves plain HTTP.
- `healthcheck.py`: the probe (`GET /healthz` on its own port). The image has no shell or curl, so it is a standard-library script.
- `compose.yaml`: the service, the `phoenix-data` volume, TLS, and the `telemetry` network.

### Evaluations

The evaluators attached to the project are recreated by hand from each domain's definitions: [`domains/example/evals/phoenix/`](../../domains/example/evals/phoenix/README.md) and [`domains/data-science/evals/phoenix/`](../../domains/data-science/evals/phoenix/README.md). They score runs offline and never gate one.

### Running it on its own

With a certificate directory of your own (it must hold `phoenix.crt` and `phoenix.key`):

```sh
PHOENIX_CERTS_DIR=/path/to/certs PHOENIX_HOST_PORT=16006 docker compose -p phoenix-check -f infra/phoenix/compose.yaml up --build -d
docker inspect --format '{{.State.Health.Status}}' phoenix-check-phoenix-1   # healthy
docker compose -p phoenix-check -f infra/phoenix/compose.yaml down -v
```

## Extension points

- **Use another tracing backend:** the services reach Phoenix only through the `Monitor` port. Write a sibling of `adapters/monitor-phoenix` registered under `governor.monitor`, and select it in each service's `GOVERNOR_MONITOR` setting in `infra/compose/compose.yaml`. The monitor port fails open: a tracing outage never stops a run.
- **Add an evaluation:** add it to your domain's `evals/phoenix/manifest.json` and its code or judge file, then recreate it in Phoenix. Each domain's contract tests check its definitions against the spans the adapter really exports.

## Tests

There is no test of this directory on its own. The compose tests (`make stack-up`, then `make stack-test`) check that spans arrive and nest as expected, and the live smoke test records how each run's spans nest. The `monitor-phoenix` adapter's tests (`uv run pytest adapters/monitor-phoenix`) cover the export side.
