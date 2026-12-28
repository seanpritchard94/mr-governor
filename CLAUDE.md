# CLAUDE.md: mr-governor

## Project Overview

mr-governor is a reference architecture for agentic programs: a phase-gated, tool-constrained workflow engine. Start with [`docs/design/reference-architecture.md`](docs/design/reference-architecture.md) (the approved design, including the ports list in section 6 and the principles in section 4).

The design principles in the reference architecture are binding. In particular: the client is not a security boundary, vendor types never cross a port, and only a service's entrypoint wires concrete adapters.

## Code Principles

- **DRY**: Don't Repeat Yourself. Extract shared logic into reusable components. If you see the same pattern three times, abstract it.
- **SOLID**, applied to this codebase:
  - **Single Responsibility**: each class and module has one reason to change. The core must not learn domain concepts (models, datasets, metrics). Those belong to a domain pack.
  - **Open/Closed**: add a capability by adding an adapter or a domain pack, not by editing the core. Extend through composition and ports.
  - **Liskov Substitution**: every adapter must pass its port's contract test suite. A subtype that needs special-casing by callers is a bug in the subtype.
  - **Interface Segregation**: keep ports small and focused. Split `RunStore`, `CallLog` and similar concerns into separate protocols rather than one wide interface.
  - **Dependency Inversion**: domain and core code depends on `typing.Protocol` ports. Only composition roots name concrete adapters.
- **OOAD patterns**: use Gang of Four and other established patterns where they fit. Don't force them where they add complexity with no benefit. Patterns already chosen for this project:
  - **Ports and Adapters** (Strategy-like): every pluggable capability (harness, models, memory, guardrails, decision models, observability, tool-server launcher) is a port with adapters. Adapters are discovered through Python entry points, with lazy loading.
  - **Null Object**: observability and memory ports ship a no-op default that fails open. Authorization and guard ports have no "off" mode and fail closed.
  - **Decorator**: wrap a port to add cross-cutting behavior, such as monitoring, a timeout, a circuit breaker or a budget breaker on `ModelClient`. Don't add retry decorators to LLM or tool calls: LLM retries belong to the gateway, tool calls are never retried automatically, and only idempotent calls may retry.
  - **Chain of Responsibility**: ordered fallbacks try each handler until one answers, such as the decision fallback from a decision model to an LLM judge to the configured fail mode.
  - **Observer**: the engine and worker publish domain events (`PhaseStarted`, `ToolCalled`, `PhaseFinished`, `RunFinished`). Audit, monitoring and memory subscribe. The loop never calls them directly.
  - **Factory**: a registry builds adapters from configuration. Don't add a factory for a single implementation with no seam.
- **Composition root**: each container has one composition root, which is its entrypoint. Modules never look up a global or reach for a service locator. Dependencies arrive through constructors.
- **Pure core, I/O at the edges**: put decision logic in pure functions over typed values. Inject `http_get`, `sleep`, `clock` and `log` so policy can be tested with no network and no wall-clock time.
- **Elegance and organization**: favor clear module boundaries, consistent naming and a logical package layout. Keep each adapter in its own package, named as in section 9 of the reference architecture (for example `adapters/llm-anthropic` or `adapters/monitor-phoenix`).

## Layering and Boundaries

- Enforce layer boundaries in CI with **import-linter**. Within the workspace, the core imports nothing else, and adapter and domain pack code imports only the core and the MCP kit (tests may also import the testkit). The core imports no vendor SDK (section 9 of the reference architecture).
- Domain logic calls ports only. It never imports or instantiates a vendor SDK.
- **Translate at the boundary**: an adapter converts vendor types, errors and response shapes into internal Pydantic models. Nothing from a vendor SDK leaks past the adapter.
- **Catch vendor exceptions in the adapter**: the adapter turns `httpx` errors, SDK exceptions and the like into domain exceptions or typed results. Callers should not need to know which vendor is in use.
- **Read the vendor's docs before writing or changing a call.** Don't infer parameter names, ID formats or endpoint behavior from variable names, error messages or trial and error. Guessing wastes credits and debugging time. Where two vendor ID formats look alike, check which one each endpoint accepts.

## Tooling

- **Python 3.14** with **uv** as the only package and project manager: a uv workspace at the repository root, one independently versioned project per package. No pip, poetry or pipenv. Commit `uv.lock`. Run everything through `uv run`, never a bare `python`.
- **Ruff** for linting and formatting: `ruff check` and `ruff format`, configured under `[tool.ruff]` in `pyproject.toml`. Select rule families `E`, `F`, `I`, `UP` and `B`, and ignore `E501` (line length is left to the formatter), unless a reason to differ is written down.
- **mypy in strict mode** with the Pydantic plugin:
  ```toml
  [tool.mypy]
  python_version = "3.14"
  strict = true
  plugins = ["pydantic.mypy"]

  [tool.pydantic-mypy]
  init_forbid_extra = true
  init_typed = true
  warn_required_dynamic_aliases = true
  ```
  Keep any exclusion narrow and comment on it (for example, generated migration code). Don't widen the exclusion to make a failure go away.
- **pytest** for tests. `uv sync --all-packages` installs the workspace packages editable, so don't add `pythonpath` entries to make imports resolve. If async tests are used, set `asyncio_mode = "auto"` once rather than marking each test.
- **pre-commit** hooks run the fast checks locally. CI runs the full set.
- **One entry point for the build.** `make build` (or an equivalent script) runs lint, format check, type check, import-linter and tests, and CI runs the same target on every pull request and every push to `main` (pushes to other branches run nothing, because their pull request runs the same checks). Run it before pushing.
- **Plain scripts** that must run without the project environment should be avoided. If one is unavoidable, it must not import the package, and its tests belong in the main pytest suite.
- **Spikes are the exception.** Each spike under `spikes/` is a standalone, throwaway project with its own `pyproject.toml`, excluded from the workspace and from every check (lint, type checks, tests and import-linter). Only these rules bind spike code: read the vendor's docs before calling an endpoint, never put secrets or credentials in the code, GOVERNOR is read-only, Writing, and the Git rules. A spike ends in a decision record (see Design Documents), and production code never imports it.

## Type Safety

- **Pydantic models over dicts** for all structured data that crosses a boundary: API request and response bodies, configuration, domain objects, messages between components, and events. Avoid passing `dict` where a typed model can represent the structure.
- **Use the Pydantic v2 API**: `model_dump()`, `model_validate()`, `model_config = ConfigDict(...)`, and `@field_validator` or `@model_validator` for custom validation. Don't use `.dict()`, `.parse_obj()` or an inner `class Config`.
- **Forbid unknown fields** on models for input we control or must check strictly (configuration, inbound requests, messages between our services, model-generated tool arguments and structured output) with `extra="forbid"`, so typos fail loudly. Models that parse vendor responses use `extra="ignore"`, so a new vendor field doesn't break calls.
- **Value types**: use frozen models or frozen dataclasses for catalog entries, enums and other values that should not change. Use an `Enum` only for sets that are closed in code, such as a role's kind (agent or engine). Phases and roles are lifecycle data declared per domain, never core enums.
- **Typed settings**: load configuration through a typed settings model (pydantic-settings, per the implementation plan), not through scattered environment reads.
- **Annotate every function signature.** `Any` is allowed only with a comment saying why. A type ignore needs a comment too.
- **Protocols, not ABCs**, for abstractions. They work with mypy and Pydantic and keep adapters decoupled.
- **Pragmatic exceptions**: when an SDK strongly prefers dicts (such as boto3 or some metadata fields), keep typed models internally and convert at the call site. Don't write type gymnastics around every SDK call.
- **Typed errors**: domain failures are exceptions or typed result values that the caller can match on. A missing answer is an explicit `None` or an error, never a guessed value.

## Security and Audit

- **The client is not a security boundary.** Enforcement (tool access, token checks, guardrails) lives in the gateways and services, and no control may depend on code in the worker (architecture principle 1). The worker may run checks only as a convenience, such as an early guard chain or a budget breaker that lets it stop cleanly. The agent worker holds no provider API keys, no signing keys and no third-party credentials. Its model calls go through the gateway's LLM listener, which holds the provider key.
- **Every service runs in its own container, and every hop between containers is HTTP(S)** (or gRPC over TLS). Stdio never crosses a container boundary, MCP servers included. Inside one container a child process is fine, such as the MCP kit's killable job process. A stdio-only third-party server gets its own container, with a stdio-to-HTTP bridge as its entrypoint, and is still marked `trust: third-party` (architecture section 11, implementation plan section 8). Tests may serve an MCP server in-process through the MCP SDK's in-memory transport.
- **Audit comes from the gateway**, not from worker-reported events. The gateway's access log becomes the record for tool calls in subphase 2.4, once tokens put `sub` and `jti` in it, and for model calls in 3.3. From then on, worker events are checked against it. Before that, audit entries are built from worker events, and nothing may treat them as proof of what the worker did.
- **Persist what you rely on.** Every tool and model call used to reach a conclusion must be recorded with enough detail to trace it back to its source. A code path that discards evidence it later relies on is a bug.
- **Meter model cost inline** in the same code path that makes the call. Don't reconstruct cost from a transcript afterward. The model catalog is the only price list, and preflight rejects a model it cannot price. The budget of record is what the gateway meters, once it meters model calls; until then the visit deadline and the worker's budget breaker bound spend.
- **Redaction before memory**: personal data is removed by memory-service before a memory write is stored.

## Testing

- **Contract suite per port.** Every adapter runs the port's shared contract tests. Passing them is the definition of a correct adapter (Liskov).
- **Unit tests run with no network.** Inject clocks, HTTP clients and sleeps, and use fakes for neighboring services.
- **Assert on the real path.** Test a feature through the same entry point production uses. For registration-style wiring (a tool added to a phase, an adapter added to a registry), test that it is reachable from the real runtime path, not only that the class exists.
- **Prove runtime behavior end to end.** A change whose effect depends on the full pipeline (the gateway, real routing, live models) is not proven by unit tests or by replaying stored outputs. Run it on the cheapest test layer that exercises what the change touches (implementation plan section 6), and show the before and after on the cases the change touches. The in-process parity suite replays canned tool calls behind the testkit's fake gateway, so it proves nothing about the agent runtime, the real gateway or a model. CI runs the compose layer only on merge and nightly, and live smoke only nightly and on demand, so a change that needs them runs them on its branch before merging. Live model runs start in subphase 2.6, once the gateway enforces roles. Say in the pull request which layer you used and what is still unproven, and when the layer that would prove it does not exist yet, list the claim in `docs/decisions/review-queue.md` with the subphase that will prove it. A passing unit suite is necessary, not sufficient.
- **Policy tests**: from subphase 2.2, a change to a policy input (implementation plan section 2 lists them) runs the policy suite before it is pushed. CI also runs it on such pull requests and on every merge.

## Migrating from GOVERNOR

- **GOVERNOR is read-only.** It is the system being migrated, and it stays the working system until mr-governor runs live. Never change it, and no changes flow back to it.
- **Port code with its tests, file by file**, as the table in section 4 of the implementation plan maps it, keeping its behavior unless the plan or a decision record says otherwise. If domain logic turns up in a generic module, move it to the domain pack in the same change.
- **The parity scenarios are the regression oracle.** A change may alter how a ported scenario runs, but not what it asserts, unless a decision record says why (implementation plan section 2), even when the plan describes the change.
- **GOVERNOR's own CLAUDE.md does not apply here.** It describes GOVERNOR's wiring (`_TOOL_TABLE`, `list_phase_tools` and so on), which mr-governor replaces with native MCP tools and roles compiled into gateway policy. It may load when GOVERNOR is an added working directory; ignore it for work in this repository.
- **Ported tests use the testkit's fakes**, not new private stubs of GOVERNOR's interfaces.

## Design Documents

- Design docs are Markdown files under `docs/`. Never generate Word or PDF design docs.
- Write each diagram as a fenced `mermaid` block inline, next to the prose it illustrates. Don't author separate `.mmd` files or commit rendered `.svg` images.
- **Keep docs in sync with the code.** The design docs are the source of truth for architecture and decisions. When a change alters behavior that a doc describes, update that doc in the same change. A doc that drifts from the code is a defect. Fix it when you find it.
- Docs that record state (what is built, what is live, what is approved) carry an as-of date. Intent and research docs say plainly that they are not current state.
- **Build status lives in the README's Status section**, as a dated list of what has shipped. A pull request that ships a subphase or a spike adds its own line there, and edits an earlier line only to update the same item (for example, when a provisional spike is finished).
- **Decision records**: spike results, every departure from the reference architecture, and the parity changes above get a short numbered record in [`docs/decisions/`](docs/decisions/) (context, decision, consequences). Numbers 0001 to 0005 are reserved for spikes S1 to S5; other records take the next free number from 0006.
- **Decisions made without a human in the loop** go in [`docs/decisions/review-queue.md`](docs/decisions/review-queue.md), with the reason, so a person can confirm or reverse them.

## Git

- **No co-authors on commits.** Company policy forbids `Co-Authored-By` lines in commit messages, in any repository.
- **CI must be green before merging.** If a pipeline fails, fix the root cause and push. Never merge a change with a failing build.
- **Review before merge.** Run a code review on the change and fix the real findings at their root cause, then review again.
- **A round cap, and what happens when it is reached, come from the person who started the run** (for example, the user's instructions for unattended work). Follow them, and list any findings still open at the cap in [`docs/decisions/review-queue.md`](docs/decisions/review-queue.md) with the subphase or follow-up that should settle them. One kind of finding blocks the merge even at the cap: one that breaks the security boundary (a control that depends on the worker, a credential that reaches the worker, an authorization or guard path that fails open), run isolation (one run reaching another run's tools, files, tokens or memory), or the audit record (a call that goes unrecorded, or a record the worker can forge). This list is complete; every other finding follows the cap. On an unattended run, leave a blocked pull request open, list the finding in the review queue for the person, and move on to other work. Without a cap, stop and ask when three review rounds in a row still find real problems. A CI failure is not a review round, and it always blocks the merge.

## Writing

- No em dashes in any documentation, comments or commit messages. Use commas, colons, parentheses or separate sentences.
