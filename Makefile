# Thin wrappers over the workspace checks. CI runs these same targets.
# `make check` runs everything except the image builds.

UV ?= uv
GROUPS := packages adapters services domains apps
PROJECTS = $(patsubst %/pyproject.toml,%,$(wildcard $(addsuffix /*/pyproject.toml,$(GROUPS))))
DOCKERFILES = $(wildcard $(addsuffix /*/Dockerfile,$(GROUPS)))

.DEFAULT_GOAL := check
.PHONY: check sync lint ruff format-check imports contracts typecheck test test-unit test-contract fmt images

check: lint typecheck test

sync:
	$(UV) sync --locked

lint: ruff format-check imports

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

# One mypy run per project: test module names repeat across projects, and
# mypy needs module names to be unique within a run.
typecheck:
	$(UV) run mypy scripts conftest.py
	@set -e; for project in $(PROJECTS); do echo "mypy $$project"; $(UV) run mypy "$$project"; done

test:
	$(UV) run pytest

test-unit:
	$(UV) run pytest -m "not contract"

# pytest exits 5 when it selects no tests, which is expected until the first
# port contract suite lands (plan 0.6).
test-contract:
	@$(UV) run pytest -m contract; status=$$?; \
	if [ $$status -eq 5 ]; then echo "No contract suites yet."; exit 0; fi; exit $$status

fmt:
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

# Build every project's Dockerfile from the repository root.
images:
	@if [ -z "$(DOCKERFILES)" ]; then echo "No project Dockerfiles yet."; fi
	@set -e; for dockerfile in $(DOCKERFILES); do \
	  project=$$(dirname "$$dockerfile"); tag="mr-governor/$$(basename "$$project"):dev"; \
	  echo "docker build $$project -> $$tag"; docker build -f "$$dockerfile" -t "$$tag" .; \
	done
