# governor-template

TODO: one or two plain sentences: what this project is and why it exists. Write for a new adopter who was not involved in its design.

## Where it fits

TODO: say which layer this is (core package, adapter, domain pack, app) and whether it runs in a container. Name the port it implements or defines (a Protocol in `governor_core.ports`), who calls it and what it calls. Link to the [codebase tour](../../docs/guides/codebase-tour.md) or the relevant section of the [reference architecture](../../docs/design/reference-architecture.md) for more. Add a small inline `mermaid` diagram only if it genuinely helps.

## Using it

TODO: how someone selects, configures or calls it.

- For an adapter: its entry point group and name (from `[project.entry-points]` in `pyproject.toml`, for example `[project.entry-points."governor.memory"]`), its options and where they are set (the service's `GOVERNOR_*` settings variable), and a short example selection.
- For a library: its main types and a short example.
- For a domain pack: its phases, its tool servers and how to run it.

## Extension points

TODO: what a user can plug in or customize here, and how. For an adapter this is usually: "It implements the `<Protocol>` port. To add another vendor, write a sibling adapter that passes the `<port>` contract suite from governor-testkit." Name the Protocol, the entry point group and the file to change. Write "None" if there are none.

## Tests

Unit tests go in `tests/unit/` and need no network:

```sh
uv run pytest <group>/<name>/tests
```

TODO: an adapter or a domain pack also runs its port's contract suite from `governor_testkit.contracts` in `tests/contract/`, by subclassing the suite as a `Test...` class and overriding its fixtures (see [governor-testkit](../../packages/governor-testkit/)). For that, add `governor-testkit` to a `dev` dependency group and `governor-testkit = { workspace = true }` under `[tool.uv.sources]`. Delete this paragraph if the project is neither.

## Learn more

TODO (optional): links to decision records in `docs/decisions/`, design sections and related subprojects. Delete this section if there are none.
