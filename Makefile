# Thin wrappers over the workspace checks. `make build` is the one entry point
# (CLAUDE.md, Tooling): lint, format check, import contracts, type check and
# tests. CI runs it on every push and pull request; run it before pushing. The
# type checks and tests of templates/ run only in CI (see docs/contributing.md).

UV ?= uv
# As in CI, fail instead of rewriting a stale uv.lock: update it on purpose
# with `uv lock` or `uv sync`.
export UV_LOCKED := 1
# uv refuses UV_FROZEN together with UV_LOCKED.
unexport UV_FROZEN
# The projects that typecheck and images act on: every workspace member,
# unless PROJECTS is given on the command line (`make typecheck PROJECTS=...`).
# A PROJECTS variable in the environment is ignored.
PROJECTS =
LIST_PROJECTS = projects="$(PROJECTS)"; \
	[ -n "$$projects" ] || projects=$$($(UV) workspace list --paths) || exit 1; \
	projects=$$(printf '%s\n' "$$projects" | sed "s|^$(CURDIR)/||")

.DEFAULT_GOAL := build
.PHONY: build sync lint ruff format-check imports contracts policy-check typecheck test test-unit \
	test-contract fmt images policy policy-test stack-build stack-catalog stack-up stack-down \
	stack-test live-up live-test live-smoke

build: lint typecheck test

sync:
	$(UV) sync --all-packages --locked

lint: ruff format-check imports policy-check

ruff:
	$(UV) run ruff check .

format-check:
	$(UV) run ruff format --check .

# The contracts are generated from the workspace members; check they are
# current, then lint against them.
imports:
	$(UV) run python scripts/workspace.py contracts --check
	$(UV) run lint-imports --no-logo

contracts:
	$(UV) run python scripts/workspace.py contracts

# The gateway policy compiled from each domain's lifecycle (plan 2.2) is
# checked in under infra/agentgateway/policy/. `make policy` rewrites it;
# policy-check fails the build when it is stale.
policy:
	$(UV) run mrg policy compile

policy-check:
	$(UV) run mrg policy compile --check

# The policy suite (plan 2.2): the checked-in policy in one real agentgateway
# container in front of stub targets for two runs. Needs Docker. Run it before
# pushing a change to a policy input (CLAUDE.md, Testing).
policy-test:
	MRG_POLICY=1 $(UV) run pytest -m policy apps/mrg-cli/tests/policy

# One mypy run per project, because test module names repeat across projects.
# MYPYPATH makes the project's src/ and root the package bases (see [tool.mypy]).
typecheck:
	$(UV) run mypy scripts conftest.py infra/tests
	@set -e; $(LIST_PROJECTS); for project in $$projects; do \
	  echo "mypy $$project"; MYPYPATH="$$project/src:$$project" $(UV) run mypy "$$project"; \
	done

# The two suites run separately, as the definition of done tracks them apart.
test: test-unit test-contract

test-unit:
	$(UV) run pytest -m "not contract"

# Every adapter and domain pack must run a port contract suite, and the run
# must select some tests (pytest exits 5 if it selects none).
test-contract:
	$(UV) run python scripts/workspace.py contract-suites
	$(UV) run pytest -m contract

fmt:
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

# Build every project's Dockerfile from the repository root, tagged
# mr-governor/<directory>:dev. --load keeps the image in the local store
# whatever the buildx driver.
images:
	@set -e; $(LIST_PROJECTS); built=no; for project in $$projects; do \
	  [ -f "$$project/Dockerfile" ] || continue; built=yes; \
	  tag="mr-governor/$$(basename "$$project"):dev"; echo "docker build $$project -> $$tag"; \
	  docker build --load -f "$$project/Dockerfile" -t "$$tag" .; \
	done; [ "$$built" = yes ] || echo "No project Dockerfiles yet."

# ----- The compose stack (plan 1.7; infra/compose/README.md) -----------------
# MRG_DOMAIN picks the domain the stack serves: example or data-science.
# MRG_RUNTIME picks the agent worker's runtime: reference (the default) or
# pydantic-ai, which adds infra/compose/runtime-pydantic-ai.yaml (plan 7.3).
MRG_RUNTIME ?= reference
ifeq ($(filter $(MRG_RUNTIME),reference pydantic-ai),)
$(error MRG_RUNTIME must be reference or pydantic-ai, not "$(MRG_RUNTIME)")
endif
COMPOSE = docker compose -f infra/compose/compose.yaml \
	$(if $(filter pydantic-ai,$(MRG_RUNTIME)),-f infra/compose/runtime-pydantic-ai.yaml)
MRG_DOMAIN ?= example
# The tag of the stack's images, so two stacks on one host need not share them.
MRG_TAG ?= dev
export MRG_TAG
STACK_PYTHON = python:3.14-slim-trixie@sha256:6d1ef73b35eb9aa9e2e268517bc82e2e8ec7a74dbac397b46c70b020331084d0
# The group that owns the Docker socket inside containers, for the engine's
# launcher (0 on Docker Desktop, the docker group on Linux).
MRG_DOCKER_GID ?= $(shell docker run --rm -v /var/run/docker.sock:/s:ro --entrypoint stat \
	$(STACK_PYTHON) -c %g /s 2>/dev/null)
MRG_STACK ?= mrg
export MRG_STACK
# The stack's pinned tool catalog (plan 6.6), which the engine reads from this
# directory. stack-catalog approves the tool-server images just built, and
# only them (an image-only approval: any live target's entry is kept).
STACK_CATALOG = infra/compose/catalog/$(MRG_STACK)/catalog.json
# MRG_WIRE picks the worker's wire protocol, and with it the model the
# standard tier binds (plan 3.1): anthropic (Messages, claude-haiku-5-5) or
# openai (Chat Completions, OpenRouter's anthropic/claude-haiku-5.5).
MRG_WIRE ?= anthropic
WIRE_MODEL_anthropic = claude-haiku-5-5
WIRE_MODEL_openai = anthropic/claude-haiku-5.5
MRG_MODEL ?= $(WIRE_MODEL_$(MRG_WIRE))
# The tiers a domain's lifecycle declares beside standard, on the same model
# (the engine refuses a tier the lifecycle does not declare): the research
# domain's Gather and Review run on fast (plan 8.3).
EXTRA_TIERS_example = , "fast": "$(MRG_MODEL)"
STACK_ENV = MRG_DOMAIN=$(MRG_DOMAIN) MRG_DOCKER_GID=$(MRG_DOCKER_GID) \
	MRG_MODEL_ADAPTER=$(MRG_WIRE) MRG_MODEL=$(MRG_MODEL) \
	MRG_EXTRA_TIERS='$(EXTRA_TIERS_$(MRG_DOMAIN))'

stack-build:
	$(COMPOSE) --profile tools build

stack-catalog:
	$(UV) run mrg catalog approve --catalog $(STACK_CATALOG) \
	  --image ds-tools=mr-governor/ds-tools:$(MRG_TAG) --image library=mr-governor/example:$(MRG_TAG)
	$(UV) run mrg policy compile --check --domain $(MRG_DOMAIN) --catalog $(STACK_CATALOG)

# memory-service is a live target (plans 4.4 and 6.6): approved, first-party,
# from the engine's listing of the gateway's shared endpoint once the stack is
# up, with the operator's key, as an operator approves one. Until then the
# engine starts, but preflight fails every run whose endpoint lists memory's
# tools. The approval is kept across stack-catalog's image approvals.
STACK_LIVE_APPROVE = MRG_ENGINE_URL=https://localhost:$${MRG_ENGINE_PORT:-8443} \
	MRG_CA_FILE=infra/certs/out/ca.crt \
	MRG_OPERATOR_KEY_FILE=infra/compose/operator/$(MRG_STACK)/operator.key \
	$(UV) run mrg catalog approve --catalog $(STACK_CATALOG) --live --first-party memory

stack-up: stack-build stack-catalog
	$(STACK_ENV) $(COMPOSE) up --detach --wait
	$(STACK_LIVE_APPROVE)

stack-down:
	$(COMPOSE) down

# The compose-layer tests (apps/mrg-cli/tests/compose and the parity
# suite's compose layer), against the stack
# that stack-up brought up for MRG_DOMAIN and MRG_RUNTIME.
stack-test:
	MRG_COMPOSE=1 MRG_DOMAIN=$(MRG_DOMAIN) MRG_RUNTIME=$(MRG_RUNTIME) MRG_WIRE=$(MRG_WIRE) $(UV) run pytest -m compose apps/mrg-cli/tests/compose \
	  domains/ds-tools/tests/parity

# ----- The live smoke test (plan 2.6; README.md, "Live smoke test") ----------
# The stack with infra/compose/live.override.yaml: the gateway's LLM listener
# sends claude-* models to Anthropic, with ANTHROPIC_API_KEY from this make's
# environment in the gateway's container only. live-test runs with the key
# removed from its own environment. live-smoke does one run per domain, on
# claude-haiku-5-5 (a few cents in all); MRG_LIVE_REPORT_DIR keeps each run's
# metered usage and cost.
LIVE_COMPOSE = $(COMPOSE) -f infra/compose/live.override.yaml
LIVE_DOMAINS ?= example data-science

live-up: stack-build stack-catalog
	@[ -n "$$ANTHROPIC_API_KEY" ] || { echo "live-up: set ANTHROPIC_API_KEY" >&2; exit 1; }
	$(STACK_ENV) $(LIVE_COMPOSE) up --detach --wait
	$(STACK_LIVE_APPROVE)

live-test:
	env -u ANTHROPIC_API_KEY -u OPENROUTER_API_KEY -u TYPESAFE_API_KEY MRG_LIVE=1 MRG_DOMAIN=$(MRG_DOMAIN) MRG_RUNTIME=$(MRG_RUNTIME) \
	  $(UV) run pytest -m live -s apps/mrg-cli/tests/live

# The stack always comes down (its gateway holds the key), and a failed run
# still fails the target.
live-smoke:
	@status=0; for domain in $(LIVE_DOMAINS); do \
	  $(MAKE) live-up MRG_DOMAIN=$$domain && $(MAKE) live-test MRG_DOMAIN=$$domain \
	    || { status=1; break; }; \
	done; $(MAKE) stack-down; exit $$status
