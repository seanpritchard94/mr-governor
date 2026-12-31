# governor-template-service

TODO: one or two plain sentences: what this service does and why it exists. Write for a new adopter who was not involved in its design.

## Where it fits

TODO: say which container this is, whether it is trusted (holds keys or credentials) or untrusted, and whether it fails open or closed. Name who calls it (through the gateway, or directly over HTTPS) and what it calls, and the ports it wires. Link to the [codebase tour](../../docs/guides/codebase-tour.md) or the relevant section of the [reference architecture](../../docs/design/reference-architecture.md) for more. Add a small inline `mermaid` diagram only if it genuinely helps.

## Using it

TODO: its API (endpoints or MCP tools), its settings (the `GOVERNOR_*` variables of its settings class, including one `AdapterSelection` per port it wires), and how to run it (for example in the compose stack, `infra/compose/compose.yaml`).

Build and check the image from the repository root (`make images` tags it `mr-governor/<directory>:dev`):

```sh
make images PROJECTS=<group>/<name>
scripts/check-image.sh "mr-governor/$(basename <group>/<name>):dev"
```

The image runs as a non-root user and its `HEALTHCHECK` expects `GET /healthz` to answer 200 on `$PORT` (8080 by default). The placeholder server in `src/governor_template_service/server.py` does only that: replace it with the service, keep the health endpoint, and keep its composition root (the one place that reads settings and builds adapters) in the service's entrypoint. Override the `HEALTHCHECK` if the service serves only HTTPS.

## Extension points

TODO: what a user can plug in or customize here, and how: usually the adapters it selects for each port (name the settings variable and the entry point group). Write "None" if there are none.

## Tests

Unit tests go in `tests/unit/` and need no network:

```sh
uv run pytest <group>/<name>/tests
```

TODO: list any other test layers this service has (compose, live) and the command that runs each.

## Learn more

TODO (optional): links to decision records in `docs/decisions/`, design sections and related subprojects. Delete this section if there are none.
