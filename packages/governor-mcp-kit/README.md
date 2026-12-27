# governor-mcp-kit

Helpers to build a domain's MCP servers (plan 1.1, architecture 7.1 and section 9). It imports only `governor-core` from the workspace (import-linter). Ported from GOVERNOR's `governor_server/state/`, `jobs.py`, `security/sanitizer.py` and the generic parts of `tools/schemas.py`, with their tests.

| Module | What it holds |
|--------|---------------|
| `server` | `KitServer`: register tools with `tool` (inline), `job_tool` (a job in a thread), `child_tool` (a job in a spawned child process) and `engine_tool` (engine-only, not fenced). Each is a native MCP tool on the SDK's low-level `Server`, validated by its parameter model. The standard tools on every server: `get_job_status` (marked job-status), `list_jobs`, `get_ledger_summary`, and the engine-only `open_visit`, `cancel_jobs`, `save_checkpoint` and `load_checkpoint`. `catalog(target)` and `catalog_from_listing` build a `ToolCatalog` with the engine-only marks; `control_plane_tools(target)` names the control-plane tools. |
| `protocol` | The wire conventions: the `_meta` key `mr-governor/tool` with `ToolMarks`, the job handle (`{"job_id"}`), `JobStatus` (pending, running, complete, failed, cancelled) and `JobResult` (text, structured content and the error flag), and the kit's refusal codes. The testkit's fake gateway and the runtime's session follow it. |
| `ledger` | `StateLedger` over a `StateBackend` (`MemoryBackend`), with a summary built from renderers (`tabular_renderer` by default), and `LedgerHandle`, which every call writes through: writes are staged and applied at once on success, dropped on error, cancel or timeout. |
| `jobs` | `JobManager`: thread and child jobs, the job timeout, memory sampling, stdout as progress, pruning, and `cancel_all`, which returns once every job has stopped. |
| `child` | The one child-process path (decision record 0005): spawn `python -m governor_mcp_kit.child`, pickle files in a per-job directory, JSON-line progress, SIGKILL of the process group on cancel. `child_probe` holds probe functions and `smoke()` for an image check. |
| `fence` | `VisitFence`: fenced tools run only between `open_visit` and `cancel_jobs`. |
| `schemas`, `sanitizer` | `ToolParams` (unknown arguments refused), `JsonDict` and `JsonListDict` (accept a JSON string of a dict), `ToolOutput` and `ToolFailure` (the message goes in the text and in structured content; refusals use the core's `refusal_code` key), and `LedgerRef` with `validate_object_refs`. |
| `run_files` | `RunFiles`: a tool server's view of the `RunStore`: its own run's artifact and checkpoint trees by name, earlier runs' read-only, never the run records. |
| `http`, `healthcheck`, `threads` | `ServeSettings` (`MRG_MCP_*`; TLS required unless `insecure_plaintext`), `build_app` and `serve` (streamable HTTP at `/mcp` and `GET /healthz`), the probe `python -m governor_mcp_kit.healthcheck`, and thread counts from the cgroup CPU limit. |

A tool function is `async def fn(ctx: ToolContext, params: P) -> ToolOutput`; a child function is a module-level `def fn(inputs, params, progress) -> ChildOutput`. Images that use child jobs must set `UV_COMPILE_BYTECODE=1` (record 0005).
