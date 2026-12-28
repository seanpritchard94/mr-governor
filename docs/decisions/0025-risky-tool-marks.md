# 0025. Risky tool calls (G4): marks in the domain's catalog, compiled into the MCP hook's metadata

- **Status:** accepted (made without a human in the loop; the review queue's "Phase 6.7" section lists each judgment call)
- **Date:** 2026-12-28
- **Code:** `governor_core.policy` (`CatalogTool.risky`, `ToolCatalog.marked_risky`, `PolicyModel.risky`), [`adapters/gateway-agentgateway`](../../adapters/gateway-agentgateway/README.md) (`mcp-guardrails.yaml`), [`services/guard-service`](../../services/guard-service/README.md) (`mcp_hook.py`), the two packs' catalogs (`domains/data-science`, `domains/example`)
- **Builds on:** [0002](0002-spike-s2-agentgateway-llm.md) (the MCP guardrail hook's contract and finding 6), [0014](0014-policy-compiler.md) (the policy compiler), [0018](0018-guard-service.md) (guard-service and the hook), [0021](0021-classifier-and-judge-guards.md) (the `guard.risky-call` question and G4's decision guard), 8.3's research pack (unmerged, PR #47)

## Context

Plan 6.7: each domain pack marks its risky tools, and the MCP guardrail hook sends calls to them to guard-service for a decision-model check. Spike S2 found that the hook receives every call for the methods it is configured with, and that the gateway can evaluate a CEL `metadata` map per call, so a `risky` flag computed from the qualified tool name is how guard-service learns which calls are risky (finding 6). 6.1 built the hook's G4 path, treating a missing flag as risky. 6.3 built G4's decision guard on `guard.risky-call@v1`, whose labelled set names tools in qualified form (`fetch/fetch`). The hook's params carry the tool name with its target prefix stripped, so G4 was asking about `fetch`, not `fetch/fetch`. Nothing compiled the flag yet, and no pack marked a tool.

## Decision

1. **The mark lives in the domain's tool catalog**, beside `engine_only`: `CatalogTool.risky`, set by `ToolCatalog.marked_risky(tools)`, which refuses a tool the catalog does not list, so a misspelt mark fails when the pack loads. The resolved `PolicyModel` carries `risky` (checked to be inside its catalog). A mark adds a check and never grants or denies a tool: the role policy is unchanged.
2. **The policy compiler writes a second file, `mcp-guardrails.yaml`**: the policy part of the `mcpGuardrails` remote processor, with `methods: {tools/call: full}`, `failureMode: failClosed` and `metadata: {sub: jwt.sub, tool: <target/tool>, risky: (<target/tool>) in [<marked tools>]}`. Deployment (6.4) adds `kind: remote`, `host` and `backendTLS`, as it adds `jwtAuth` beside `mcp-policies.yaml`. `make policy-check` keeps it current.
3. **The hook sends G4 the qualified name.** The compiled `tool` key carries `target/tool`, and guard-service uses it as the G4 item's `tool`, falling back to the params' bare name when the key is missing or not a string. G4 then screens the name the domain marked and the question was calibrated on. A missing `risky` still counts as risky.
4. **The marks:** the research domain marks `fetch/fetch` (its egress tool, as [8.1's record](0018-research-domain-third-party-fetch.md) said). Data science marks `ds-tools/create_formula_column` (it evaluates a model-written expression in the tool server, ds-tools' only code-evaluation surface) and `ds-tools/generate_submission` (it writes the run's deliverable under a file name the model picks).

## What was verified

- The real agentgateway v1.8.1 evaluates the compiled `tool` and `risky` expressions: guard-service's gateway test (`MRG_GUARD_GATEWAY=1`) now configures the hook with `guardrail_processor` for a catalog that marks `tools/key`; a call to `key` reaches G4 named `tools/key`, and a call to `echo` skips G4.
- Each pack's marks reach the checked-in `mcp-guardrails.yaml` through the engine's own resolution (`resolve_domain`) and `mrg policy compile`.

## Consequences

- Nothing deployed loads `mcp-guardrails.yaml` yet. 6.4 turned the hook on with a fixed `risky: "false"`, and it stays that way when 6.7 lands on main (review queue, "Merge steward: 6.7 on 6.4"), so no call reaches G4 in the stack.
- In the stack, G4 has no chain (record 0021: guard-service cannot yet reach the gateway's LLM listener), so once 6.4 turns the hook on, every call to a marked tool is refused until G4's decision guard is wired. That is fail closed, as G4 must be, but it would stop research runs at their first `fetch`, so the compiled marks and a G4 chain must reach the stack together; that is left to a person.
- Every risky call costs one decision call (Jev's p99 0.42 s, record 0021). `create_formula_column` may be called tens of times a run.
- 6.6's pinned catalog (unmerged, PR #49) also builds on `ToolCatalog`; whichever merges second keeps the `risky` field.
