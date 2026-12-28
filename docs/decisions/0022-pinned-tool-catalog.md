# 0022. The pinned tool catalog (G7)

- **Status:** accepted (subphase 6.6; the review-queue section "Phase 6.6 (pinned tool catalog)" asks a human to confirm the judgment calls)
- **Date:** 2026-12-28
- **Builds on:** [0007](0007-run-store-layout-and-launcher.md) (launch by digest), [0014](0014-policy-compiler.md) (the `catalog` role and the shared endpoint), [0018](0018-gateway-enforcement.md) (the run binding), [0019](0019-worker-engine-audit.md) (the preflight catalog listing)
- **Code:** `packages/governor-core` (`governor_core.policy.pinned`, the engine's preflight and per-visit checks), `packages/governor-mcp-kit` (`governor_mcp_kit.list_tools`), `apps/mrg-cli` (`mrg catalog approve`, `mrg policy compile --catalog`), `services/engine` (`GOVERNOR_TOOL_CATALOG`, `GET /catalog/tools`), `packages/governor-testkit` (`governor_testkit.catalog`), `infra/compose`, `Makefile`

## Context

Architecture 7.2 and plan 6.6 guard the tool supply chain (G7): a tool's
description and schema are prompt text the model trusts, so a changed
description is a prompt injection and a changed schema can reroute a call.
Until 6.6 the engine started whatever image digest its `images` setting
named and checked only that every role's tool was listed (2.4). The review
queue's open finding 1 asked for an image-only approval, so a compose build
never re-approves a third-party listing.

## Decision

1. **The catalog is one JSON file of pinned targets** (`PinnedCatalog`).
   Each target records how it was listed (`image` for a per-run server the
   engine launches, `live` for any other target behind the gateway), its
   trust (`first-party` or `third-party`; a launched image is always
   first-party), for an image its repository and digest, the time it was
   approved, and its tools: name, description, input and output schemas and
   a SHA-256 over their canonical JSON (sorted keys), plus a hash of the
   whole listing. Every hash is checked when the file is read, so a hand
   edit fails loudly rather than approving itself.
2. **`mrg catalog approve` is the only writer.** `--image TARGET=REF`
   resolves the reference to its local image id, runs the image's
   list-tools entrypoint offline (`docker run --rm --network none
   --read-only --cap-drop ALL`, `python -m governor_mcp_kit.list_tools
   --target TARGET`) and pins that listing with the id. Only that target
   changes: this is the image-only approval compose and CI run on what they
   have just built (settles open finding 1). `--live` asks the engine
   (`GET /catalog/tools`) to list the gateway's shared endpoint with a
   catalog token and replaces every live target with what it lists. The
   command prints each change, tool by tool, writes atomically, and has a
   `--check` mode.
3. **The list-tools entrypoint is the MCP kit's.** A tool server package
   registers a no-argument factory of its `KitServer` under the
   `governor.tool_server` entry point (ds-tools and notes do), and the kit
   prints what `tools/list` would return without serving. The testkit
   approves the same listing for in-process tests (`approve_kits`), so the
   parity suite and the example domain's runs prove the offline listing
   equals the one a gateway session reads.
4. **The engine reads the catalog at the start of every run** (a
   `PinnedCatalogSource`; the service's is a file, `GOVERNOR_TOOL_CATALOG`,
   read once at start too, so a bad file, or one that does not approve the
   domain's role tools and images, stops the engine). A re-approval
   takes effect at the next run without a restart. The run then:
   - fails before any launch if a role names a tool the catalog does not
     approve, or a tool server has no approved image;
   - launches each tool server from the approved image (the `images`
     setting is gone);
   - at preflight, lists every tool on the run's endpoint with a catalog
     token and fails the run (`CatalogDriftError`) on any difference from
     the catalog in any target, launched or live: a tool added (an
     unapproved target's tools included), removed, or changed. Only the
     images this domain launches are expected, since one catalog may
     approve several domains' images (the compose stack's does);
   - at the start of every phase visit, lists again and compares the
     third-party targets only, so a third-party tool changed after preflight
     stops the run at the next visit (the Phase 6 exit). These checks read
     the engine's own listing: a server that shows the engine the approved
     tools and the worker other ones is not caught (see Consequences). A
     tool listed twice is drift, whatever either copy says.
5. **`mrg policy compile --catalog FILE`** fails (exit 1) if a compiled
   domain's role names a tool the catalog does not approve. Compile stays
   offline; without `--catalog` it checks the domain manifest as before, so
   CI's `policy-check` needs no catalog.
6. **The compose stack approves its own builds.** `make stack-up` runs
   `make stack-catalog` (an image-only approval of the images it built into
   `infra/compose/catalog/<MRG_STACK>/catalog.json`, then `mrg policy
   compile --check --catalog`), and the engine mounts that directory
   read-only. The directory, not the file, is mounted, since an atomic
   replace would leave a file mount on the old inode.
7. **The fake gateway's catalog role lists every served tool**, as the
   compiled rule does, and only a catalog token may use its shared
   endpoint (a URL that names no run), so unapproved targets and the
   approval listing are testable in process.

## Consequences

- A description or schema change in a first-party tool server shows up as
  drift at the first run after a rebuild that was not approved; compose
  approves its own build, so the change is visible in `mrg catalog approve`'s
  output rather than in a reviewed diff. A deployment that wants review
  approves on a separate step and keeps the catalog file under change
  control.
- The comparison costs one listing per run, plus one per visit when any
  target is third-party.
- **The engine compares its own listings, not the worker's.** A launched
  server is pinned by digest, so its listings cannot differ; a live server
  that answers each `tools/list` differently (the approved listing to the
  engine's catalog token, an injected one to the worker's phase token) passes
  every check here. Only a comparison of every response at the gateway
  closes that: the guard-service option (the MCP guardrail hook, which spike
  S2 showed can see and rewrite listings), not built because 6.1's
  guard-service is not merged. Until then, a third-party target is trusted
  not to answer adaptively.
- Nothing in the stack is a live target yet: memory-service (Phase 4) and the
  third-party server (Phase 8) are the first, and should run `mrg catalog
  approve --live` (with `--first-party memory`) once the engine is up.
