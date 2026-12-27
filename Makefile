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
.PHONY: build sync lint ruff format-check imports contracts typecheck test test-unit test-contract fmt images

build: lint typecheck test

sync:
	$(UV) sync --all-packages --locked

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

# One mypy run per project, because test module names repeat across projects.
# MYPYPATH makes the project's src/ and root the package bases (see [tool.mypy]).
typecheck:
	$(UV) run mypy scripts conftest.py
	@set -e; $(LIST_PROJECTS); for project in $$projects; do \
	  echo "mypy $$project"; MYPYPATH="$$project/src:$$project" $(UV) run mypy "$$project"; \
	done

# The two suites run separately, as the definition of done tracks them apart.
test: test-unit test-contract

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

# Build every project's Dockerfile from the repository root, tagged
# mr-governor/<directory>:dev. --load keeps the image in the local store
# whatever the buildx driver.
images:
	@set -e; $(LIST_PROJECTS); built=no; for project in $$projects; do \
	  [ -f "$$project/Dockerfile" ] || continue; built=yes; \
	  tag="mr-governor/$$(basename "$$project"):dev"; echo "docker build $$project -> $$tag"; \
	  docker build --load -f "$$project/Dockerfile" -t "$$tag" .; \
	done; [ "$$built" = yes ] || echo "No project Dockerfiles yet."
