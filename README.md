# mr-governor

A reference architecture for agentic programs. mr-governor is a phase-gated, tool-constrained workflow engine. Every capability (agent harness, models, tools, memory, guardrails, decision models and observability) sits behind a pluggable interface, and tool access is enforced at the gateway rather than in the agent.

## The name

mr-governor is the successor to GOVERNOR, which stands for **G**oal-**O**riented **V**ariable **E**xecution & **R**ecursive **N**ode **O**rchestration **R**untime.

The "Mr." is a hat tip to Mel Brooks and the *Spaceballs* scene where Dark Helmet mixes up the coffee machine and the radar: Mr. Coffee and Mr. Radar.

## Status

As of 2026-12-27: the design is approved and Phase 0 is under way. Spikes S1 and S2 (agentgateway) and S4 (decision models, provisional until run with a key) have decision records in [`docs/decisions/`](docs/decisions/); the workspace and CI (0.1) and spikes S3 and S5 are in progress. Start with the [reference architecture](docs/design/reference-architecture.md), then read the [implementation plan](docs/design/implementation-plan.md).
