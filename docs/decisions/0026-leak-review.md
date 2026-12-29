# 0026. Leak review: what the research domain needed outside its own pack

**Status:** Accepted (unattended; see the review queue, Phase 8.4) · **Date:** 2026-12-28 · **Subphase:** 8.4 · **Spec:** [research-domain.md](../design/research-domain.md) section 8 · **Follows:** [0045](0045-research-domain-third-party-fetch.md), [0046](0046-research-tool-servers.md)

## Context

Plan 8.4 counts any change the second domain needs in `governor-core` as a leak: each is fixed properly in the core, recorded, and given a test that would have caught it. The brief for this subphase widened the review to shared code generally (the services, adapters, compose stack and build), since a domain fact hard-coded in the deployment is the same defect one layer out.

The review read every change 8.1 to 8.3 (PRs #40, #46 and #47) made outside `domains/example`, `infra/mcp-fetch`, `infra/corpus-web` and the research corpus, and checked each of the six places the spec (section 8) asked 8.4 to look.

## What the research domain changed in shared code

| Change | Where | Domain-specific? | Outcome |
|--------|-------|------------------|---------|
| Shared targets (`gateway.shared_targets`) | `adapters/launcher-docker` | The mechanism is generic. Its use was not: every run's endpoint got every configured shared target, so data-science runs got `fetch` (8.2 review queue, item 3), and the core had no way to say which targets a domain calls but does not launch (spec item 1). | **Leak 2**, fixed below. |
| `MODELS_example` and `MODELS_data-science` | `Makefile`, `ci.yml`, compose | Yes: the build had to know each domain's tiers, because the core refused an engine default for a tier the lifecycle does not declare (8.3 review queue, item 6). | **Leak 1**, fixed below. |
| `fetch` and `corpus-web` services, the `fetch-key` volume, their certificates | `infra/compose`, `infra/certs` | Deployment of the research domain's third-party target. The stack runs one domain's targets beside another's, as it runs ds-tools' image beside the example image. | Not a leak. With leak 2 fixed, only runs whose domain calls `fetch` reach it. |
| `GOVERNOR_IMAGES` key `notes` to `library`; `MRG_NOTES_IMAGE` kept its name | compose, `services/engine` test fixture | Configuration of which images the launcher may start, by target. | Not a leak. The variable's stale name is cosmetic (8.3 item 2). |
| Compose tests for the research run and `fetch` | `apps/mrg-cli/tests/compose` | Tests of the deployment, skipped for the other domain. | Not a leak. |

`governor-core` gained no code from 8.1 to 8.3: `git diff origin/main...phase8-domain-pack -- packages/governor-core` is empty. The two fixes below are the core changes this domain needed, made here.

## The spec's six places to look

1. **Shared targets on a run's endpoint.** A leak (leak 2).
2. **Third-party target fields** (`trust`, `credentials`). Neither has a core type. 8.2 put the credential in the launcher's per-target `policies` (deployment configuration, a `backendAuth` file reference), and `trust` waits for the pinned catalog (6.6). Nothing assumes ds-tools. Not a leak.
3. **Several backtrack triggers from one phase.** The backtrack cap counts per (from, to) edge, the stagnation rule takes a set of triggers, and the budget-exhausted trigger is an ordered preference over the phase's own triggers. Review's two backtracks (`revise`, `needs_evidence`) ran without a core change, and the pack's tests exercise both. Not a leak.
4. **Per-phase tiers.** The engine binds each phase's tier to a model and sends the phase its model in `PhaseSpec.model`; the example's tests check each phase's tier. The LLM listener's side (3.3) has not merged. Not a leak in the core; leak 1 was in how the deployment bound tiers.
5. **Untrusted third-party content.** Every tool result renders as `Source.TOOL_RESULT` whatever its target; nothing in prompt assembly or the message types reads a target name. The vocabulary scan below finds no target name in shared code. Not a leak.
6. **Fitness without metric names.** The progress signal returns a value and a direction, the stagnation rule names its own triggers, and the core knows no metric. Not a leak.

## Decision

### Leak 1: the deployment had to bind exactly each domain's tiers

`bind_models` refused any binding for a tier the lifecycle does not declare, and the engine passed it its defaults merged with the request's. Data science declares `standard`; research declares `fast` and `standard`. So one engine configuration could not serve both, and the Makefile carried a tier binding per domain.

**Fix:** `bind_models(schema, models, catalog, *, defaults=...)` keeps the request's own binding strict (a tier the lifecycle does not declare is still refused, so a misspelt tier in a run's request fails), and skips a default for a tier the lifecycle does not declare: it is another domain's. A misspelt default leaves the declared tier unbound, which is still refused. The engine passes its defaults separately. Compose binds `fast` and `standard` for every domain, and `MRG_MODELS` and `MODELS_<domain>` are gone.

**Test:** `test_the_engine_defaults_may_bind_tiers_another_domain_declares` (core).

### Leak 2: the core could not say which targets a domain calls but does not launch

`EngineProfile.tool_servers` lists the targets the engine launches. A target the domain calls that the deployment runs (`fetch`, later memory-service on run endpoints) had no place in the core, so the Docker launcher joined every configured shared target to every run.

**Fix:** `LaunchRequest.shared_targets`, a set of target names, which the engine fills for each launch with `shared_targets(resolved, profile)`: every target the domain's resolved roles name that the profile does not launch. It is derived, not declared, so no pack changes and no manifest can disagree with the roles. The Docker launcher joins only the configured shared targets the request names and ignores a named target it is not configured with (the roles' tools are checked against the catalog elsewhere; memory-service, for example, is a static target of the gateway's shared endpoint, not a run-endpoint shared target, in Phase 4's design). Removal still removes every configured shared name, which the gateway answers with 404 for one that never joined, so an engine restart leaves nothing routed.

**Tests:** `test_shared_targets_are_the_named_targets_no_launch_starts` (core), `test_only_the_shared_targets_the_run_names_join_its_endpoint` (launcher), `test_a_data_science_run_joins_no_shared_target` (data science), the example's happy path asserting its launch names `fetch`, and `test_a_data_science_run_endpoint_does_not_get_fetch` (compose, data-science stack).

### A test for leaks by name

`packages/governor-core/tests/unit/test_domain_free.py` reads every domain pack's `lifecycle.yaml` in the workspace and collects the words only that domain owns: its id, phases, roles, targets, tools, triggers, tiers, and the keys and names in its `domain_config` (goal tool lists, metric names), plus a few words each domain's data is made of (`dataset`, `target_col`, `corpus`, `citation` and so on). A short list of words a lifecycle uses that belong to the core (the default success trigger, `goals`, `prompts`, the control-plane tools and the kit's `get_job_status`) is excluded. It then walks the code of every shared project, found from the workspace layout (every project under `packages/`, `adapters/`, `services/` and `apps/` but the testkit), and fails on any variable, function, class, parameter or keyword name, or any string literal that is a name rather than prose, that is one of those words, matched with its case. Attribute names are not read (`asyncio.gather` is another object's API), nor are docstrings, comments and prose strings, so naming ds-tools as an example in documentation stays allowed. A new domain is covered by adding its pack (its lifecycle extends the vocabulary), and a new shared service by adding its project.

It does not read configuration (the Makefile, compose, CI), where both leaks above lived; their own tests cover them.

It passes on this branch. import-linter's `core-is-independent` contract already catches a leak by import.

## Consequences

- One engine configuration serves every domain. A deployment binds every tier any of its domains uses.
- A deployment can run shared targets for several domains, and each domain's runs see only their own. A shared target that is down no longer affects runs whose domain does not call it (Phase 4 saw agentgateway answer 500 for a whole run endpoint when one of its targets was down).
- `LaunchRequest` and the Docker launcher's registrar gained a field and a keyword argument. Parallel branches that change them (2.3's probe tokens, 6.6's pinned catalog) merge beside it.
- The testkit is not scanned: its reference pack and fakes mirror GOVERNOR's scenarios by design and serve tests only.
- Not proven here: a live model run of the research domain (2.6's live path has not merged), and the LLM listener honouring per-phase tiers (3.3).
