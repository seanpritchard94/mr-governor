# governor-mcp-kit

Building blocks for a domain's MCP tool server. You write the tools as typed async functions; the kit gives every server the HTTPS transport, a per-run state ledger, slow tools as killable jobs, the visit fence, argument checking, checkpoints and a health probe, so the engine and the gateway can treat all tool servers alike.

## Where it fits

A shared library in `packages/`. It imports only `governor-core` from the workspace (import-linter checks this). It is not a port adapter: a tool server is a container, not an adapter.

- **Domain tool servers** build on it, such as the research domain's `library` server ([`domains/example`](../../domains/example/)) and [`domains/ds-tools`](../../domains/ds-tools/). Each runs in its own container, one per run, started by the engine's launcher.
- **The gateway** (agentgateway) is the only caller: it forwards the agent's and the engine's tool calls to the server over MCP streamable HTTP, after checking the caller's role.
- **The engine** calls the kit's engine-only tools (`open_visit`, `cancel_jobs`, `save_checkpoint`, `load_checkpoint`) through the gateway around every visit.
- **governor-runtime** and the testkit's fake gateway follow the kit's wire conventions (`protocol`), for example to poll job handles.

```mermaid
flowchart LR
  A[agent-worker] --> G[agentgateway]
  E[engine] --> G
  G -- MCP over HTTPS --> S["tool server<br/>(KitServer)"]
  S --> RS[(run store)]
```

See [architecture 7.1](../../docs/design/reference-architecture.md#71-identity-and-tool-access-at-the-mcp-gateway) and [7.2](../../docs/design/reference-architecture.md#72-several-mcp-servers-per-domain).

## Using it

### A minimal tool server

This server keeps notes for one run. It was checked against the kit's API by serving it through the MCP SDK's in-memory client.

```python
import asyncio

from pydantic import Field

from governor_mcp_kit.http import ServeSettings, serve
from governor_mcp_kit.schemas import ToolFailure, ToolOutput, ToolParams
from governor_mcp_kit.server import KitServer, ToolContext


class AddNote(ToolParams):  # ToolParams refuses unknown arguments
    text: str = Field(min_length=1, max_length=500, description="The note to keep.")


class NoParams(ToolParams):
    pass


async def _notes(ctx: ToolContext) -> list[str]:
    if "notes" not in await ctx.ledger.list_keys():
        return []
    return list(await ctx.ledger.get("notes"))


def build() -> KitServer:
    kit = KitServer("notes", instructions="Keeps short notes for one run.")

    @kit.tool(params=AddNote, description="Keep a note.")
    async def add_note(ctx: ToolContext, params: AddNote) -> ToolOutput:
        notes = await _notes(ctx)
        if params.text in notes:
            raise ToolFailure("That note is already kept.", code="duplicate_note")
        notes.append(params.text)
        await ctx.ledger.put("notes", notes)  # applied only if the call succeeds
        return ToolOutput(message=f"Kept note {len(notes)}.", data={"count": len(notes)})

    @kit.tool(params=NoParams, fenced=False, description="List the notes.")
    async def list_notes(ctx: ToolContext, params: NoParams) -> ToolOutput:
        notes = await _notes(ctx)
        return ToolOutput(message="\n".join(notes) or "No notes yet.", data={"notes": notes})

    return kit


def main() -> None:
    asyncio.run(serve(build(), ServeSettings()))  # reads MRG_MCP_*


if __name__ == "__main__":
    main()
```

What this gives you:

- The server lists `add_note` and `list_notes` plus the kit's standard tools: `get_job_status`, `list_jobs`, `get_ledger_summary`, and the engine-only `open_visit`, `cancel_jobs`, `save_checkpoint` and `load_checkpoint`.
- `add_note` is fenced (the default): it is refused with refusal code `visit_closed` until the engine calls `open_visit`. `list_notes` is unfenced, which also makes it read-only: a ledger write fails the call.
- Arguments are checked against the parameter model, and a bad call gets an error result the model can correct, never an exception.
- `ToolFailure` becomes an error result whose structured content carries `refusal_code: "duplicate_note"`, which gates and `ToolCalled` events read.

For a real example, read `domains/example/src/governor_example/library.py` (the tools) and `server.py` (the container's entrypoint, which reads the launcher's `MRG_*` variables and gives the server a `RunFiles` view of the run store).

### Serving it

`ServeSettings` reads `MRG_MCP_*` variables: `MRG_MCP_HOST` (default `0.0.0.0`), `MRG_MCP_PORT` (default `8443`), `MRG_MCP_MCP_PATH` (default `/mcp`), `MRG_MCP_TLS_CERT_FILE` and `MRG_MCP_TLS_KEY_FILE`, `MRG_MCP_TLS_CA_FILE` (which the health probe trusts), and `MRG_MCP_REQUIRE_CALLER`. TLS is required: without a certificate the settings refuse to load unless `MRG_MCP_INSECURE_PLAINTEXT=true`, which is for local tests only. `serve` exposes MCP at the path and `GET /healthz`; the image's `HEALTHCHECK` runs `python -m governor_mcp_kit.healthcheck`.

Behind a gateway that names every caller (the compose stack), set `MRG_MCP_REQUIRE_CALLER=true`: a fenced call with no `x-mrg-caller-sub` header is then refused, so a gateway that lost that setting fails closed.

### Modules

| Module | What it holds |
|--------|---------------|
| `server` | `KitServer`: register tools with `tool` (inline), `job_tool` (a job in a thread), `child_tool` (a job in a spawned child process; called with the function, not used as a decorator) and `engine_tool` (engine-only, not fenced). Each is a native MCP tool on the SDK's low-level `Server` (`kit.server`), validated by its parameter model. `catalog(target)` and `catalog_from_listing` build a `ToolCatalog` with the engine-only marks; `control_plane_tools(target)` names the control-plane tools. `save_checkpoint` pickles the ledger into the run's checkpoint tree and returns its name and sha256; `load_checkpoint` checks that hash before it unpickles anything. |
| `protocol` | The wire conventions: the `_meta` key `mr-governor/tool` with `ToolMarks`, the job handle (`{"job_id"}`), `JobStatus` (pending, running, complete, failed, cancelled) and `JobResult` (text, structured content and the error flag), and the kit's refusal codes. The testkit's fake gateway and the runtime's session follow it. |
| `ledger` | `StateLedger` over a `StateBackend` (`MemoryBackend`), with a summary built from renderers (`tabular_renderer` by default), and `LedgerHandle`, which every call writes through: writes are staged and applied at once on success, dropped on error, cancel or timeout. `get` raises `KeyError` for a missing key, so check `list_keys` first. |
| `jobs` | `JobManager`: thread and child jobs, the job timeout, memory sampling, stdout as progress, pruning, and `cancel_all`, which returns once every job has stopped. |
| `child` | The one child-process path: spawn `python -m governor_mcp_kit.child`, pickle files in a per-job directory, JSON-line progress, SIGKILL of the process group on cancel. `child_probe` holds probe functions and `smoke()` for an image check. |
| `fence` | `VisitFence`: fenced tools run only between `open_visit` and `cancel_jobs`, and a call that names its caller (the gateway's `x-mrg-caller-sub` header) only for the open visit's token subject or the engine that opened it. |
| `schemas`, `sanitizer` | `ToolParams` (unknown arguments refused), `JsonDict` and `JsonListDict` (accept a JSON string of a dict), `ToolOutput` and `ToolFailure` (the message goes in the text and in structured content; refusals use the core's `refusal_code` key), and `LedgerRef` with `validate_object_refs`, which checks that an argument names a key the ledger holds. |
| `run_files` | `RunFiles`: a tool server's view of the `RunStore`: its own run's artifact and checkpoint trees by name, earlier runs' read-only, never the run records. |
| `list_tools` | The list-tools entrypoint: `python -m governor_mcp_kit.list_tools` prints a server's listing as JSON without serving, from the package's `governor.tool_server` entry point. `mrg catalog approve` runs it on each image offline. |
| `http`, `healthcheck`, `threads` | `ServeSettings`, `build_app` and `serve`; the probe `python -m governor_mcp_kit.healthcheck`; and thread counts for native libraries from the cgroup CPU limit (`cpu_limit`, `thread_env`). |

A tool function is `async def fn(ctx: ToolContext, params: P) -> ToolOutput`. A child function is a module-level `def fn(inputs, params, progress) -> ChildOutput`, where `inputs` holds the ledger keys named by the tool's `reads` and `ChildOutput` carries the output and the ledger writes to apply. Images that use child jobs must set `UV_COMPILE_BYTECODE=1` ([decision record 0005](../../docs/decisions/0005-spike-s5-realmlp-linux.md)).

## Extension points

- **Your tools** are the extension point: register them on a `KitServer` by how they run: the decorators `@kit.tool` (inline), `@kit.job_tool` (a thread job) and `@kit.engine_tool` (engine-only), or, for a child-process job, a plain call `kit.child_tool(fn, params=..., description=..., reads=...)` with a module-level function (see `domains/ds-tools/src/governor_ds_tools/server.py`).
- **Register the server for catalog approval.** Add a no-argument factory that returns the server with every tool registered, and publish it in the package's `pyproject.toml`:

  ```toml
  [project.entry-points."governor.tool_server"]
  library = "governor_example.catalog:listing_server"
  ```

  The engine fails a run when the gateway lists a tool the pinned catalog does not hold, so a server's tools must be approved (`mrg catalog approve`) before it runs.
- **Ledger storage**: `StateLedger` takes any `StateBackend` (`put`, `put_many`, `get`, `list_keys`); the kit ships `MemoryBackend`. Ledger summaries take custom `SummaryRenderer` functions.
- **Declare the tools in the domain.** A server's tools reach an agent only through a role in the domain's `lifecycle.yaml`, compiled into gateway policy. See [getting started, part 2](../../docs/guides/getting-started.md#part-2-adapt-it-to-your-own-domain).

## Tests

```sh
uv run pytest packages/governor-mcp-kit/tests
```

A tool server built on the kit should also run the testkit's `KitToolServerContract` (`governor_testkit.contracts.tool_server`) from its `tests/contract/`, as `domains/ds-tools/tests/contract/test_tool_server.py` does. It checks the kit's marks and standard tools, that every schema refuses unknown arguments, and that a fenced tool is refused outside a visit. An image that uses child jobs can run `governor_mcp_kit.child_probe.smoke()` at build time.

## Learn more

- [Decision record 0006](../../docs/decisions/0006-mcp-kit-visit-fence-and-jobs.md): the visit fence and jobs.
- [Decision record 0005](../../docs/decisions/0005-spike-s5-realmlp-linux.md): the child-process path.
- [Decision record 0022](../../docs/decisions/0022-pinned-tool-catalog.md): the pinned tool catalog.
- [Decision record 0046](../../docs/decisions/0046-research-tool-servers.md): the research domain's tool servers.
- Ported from GOVERNOR's `governor_server/state/`, `jobs.py`, `security/sanitizer.py` and the generic parts of `tools/schemas.py`, with their tests.
