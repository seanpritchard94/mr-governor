# Contributing

mr-governor is a `uv` workspace on Python 3.14 (architecture section 9). Every directory under `packages/`, `adapters/`, `services/`, `domains/` and `apps/` that holds a `pyproject.toml` is a workspace member: its own project, with its own version, dependencies and tests, and its own Dockerfile when it runs as a container.

New to the code? The [codebase tour](guides/codebase-tour.md) explains what each directory holds and how a run moves through it, and [getting started](guides/getting-started.md) shows how to run the stack and build a domain. This guide is the rules and tools for changing the code.

## Setup

You need `uv` 0.11.21 or later, `make` and Docker. uv installs Python 3.14 if it is missing.

```sh
uv sync --all-packages         # every workspace member, plus the developer tools
uv run pre-commit install      # optional: ruff on each commit, mypy and import-linter on push
```

The workspace root is not a package, and `uv sync --all-packages` installs every member in editable mode into one `.venv`, so no `pythonpath` settings are needed. It also updates `uv.lock` when a `pyproject.toml` changed. The `make` targets, like CI, refuse a stale `uv.lock` instead of rewriting it, so run `uv sync --all-packages` (or `uv lock`) after changing dependencies.

## Running the checks

`make build` is the one entry point: it runs `make lint` (ruff, ruff format, the import contracts), `make typecheck` and `make test`, exactly as CI's "Lint, types and tests" job does. Run it before pushing. Each target is a thin wrapper:

| Target | Runs |
|--------|------|
| `make ruff` | `uv run ruff check .` |
| `make format-check` | `uv run ruff format --check .` (`make fmt` fixes lint and formatting) |
| `make imports` | checks `.importlinter` is current, then `uv run lint-imports` |
| `make typecheck` | `uv run mypy` in strict mode, over `scripts/`, then once per project (`PROJECTS="a b"` limits it) |
| `make test` | `make test-unit` (`pytest -m "not contract"`), then `make test-contract`: `scripts/workspace.py contract-suites` (every project under `adapters/` and `domains/` runs a port contract suite), then `pytest -m contract`, which fails if it selects no tests |
| `make policy-check` | part of `make lint`: `mrg policy compile --check` fails if the compiled gateway policy under `infra/agentgateway/policy/` is stale (`make policy` rewrites it) |
| `make policy-test` | the policy suite: the compiled policy in a real agentgateway container (needs Docker; not part of `make build`; CI runs it when a policy input changes) |
| `make images` | `docker build --load` of every project's Dockerfile, from the repository root, tagged `mr-governor/<directory>:dev` (`PROJECTS=` limits it) |

mypy runs once per project because test module names repeat across projects (every project can have `tests/unit/test_version.py`), and mypy needs module names to be unique within a run. Within a project, `explicit_package_bases` names test modules from the project root (`tests.unit.test_x`, `tests.contract.test_x`), so test directories need no `__init__.py` and suites may reuse file names. pytest uses `--import-mode=importlib` for the same reasons.

CI is four workflows under `.github/workflows/`, plus `live.yml` for the live smoke test. Each of the four runs on pull requests and on every push to `main`. Pushes to other branches run nothing, because the branch's pull request runs the same checks. Each also runs nightly, but only when `main` has moved since that workflow's last successful nightly run: `nightly-gate.yml` decides, so a quiet night costs one short job per workflow.

| Workflow | What it runs | On a pull request |
|---|---|---|
| `ci.yml` | **Lint, types and tests:** `make build` | always |
| `images.yml` | **Templates and container images:** creates an adapter and a service from the templates in its throwaway checkout and checks them (lint, types, tests, import contracts), builds every project's Dockerfile, checks the template service's image with `scripts/check-image.sh` and the ds-tools image, and finally checks that each import contract breaks when its rule is broken | only when it changes a Dockerfile, the templates, `scripts/`, the Makefile, a `pyproject.toml`, `uv.lock`, `.importlinter`, ds-tools or the workflow |
| `policy.yml` | **Policy suite:** `make policy-test` | only when it changes a policy input (the list is in the workflow) |
| `compose.yml` | **Compose stack:** an example run and a data-science run through the full stack, and the data-science run again on the OpenAI wire | only while it carries the `compose` label: when the label is added, and on each later push. Adding any other label runs nothing |
| `live.yml` | **Live smoke test:** one run per domain on a live model (needs the `ANTHROPIC_API_KEY` secret) | never: nightly when `main` has moved, and on demand (`workflow_dispatch`) |

The pull-request filters sit on the workflow triggers, so a skipped workflow starts no runner and costs nothing. A break the images filter misses (a code change that stops an image building) shows on the push to `main`.

`make ruff` and `make format-check` lint `templates/` with everything else, but the templates are not workspace members, so only that CI job type-checks and tests them. To try a template change locally, create a project from it as below and run `make build`. Then delete the project and restore the files that creating it changed: `git checkout -- uv.lock .importlinter`.

## Adding a package

Create it from the template, then sync:

```sh
uv run python scripts/workspace.py new package adapters/monitor-phoenix
uv sync --all-packages   # adds the member to uv.lock
make build
```

The script copies `templates/package/` (a `pyproject.toml`, a `src/` layout with a `py.typed` marker, and a unit test, leaving out caches and other local clutter), names the distribution `governor-<name>` and the import package `governor_<name>` (pass `--name` to choose another distribution name), and regenerates the import contracts. Commit the new directory, `uv.lock` and `.importlinter` together. You never edit the root `pyproject.toml` to add a package.

Inside the new project:

- Declare workspace dependencies twice: in `[project] dependencies` (or a `[dependency-groups]` group, for `governor-testkit`), and as `{ workspace = true }` under `[tool.uv.sources]`. The template already depends on `governor-core`.
- Put unit tests in `tests/unit/`. An adapter (and a domain pack) runs its port's contract suite from `governor_testkit.contracts` in `tests/contract/`, by subclassing the suite as a `Test...` class and overriding its fixtures; pytest marks those tests `contract` automatically, and `make test` runs them as their own pytest run after the unit tests. `make test` fails for a project under `adapters/` or `domains/` with no such module.
- Keep the version in `pyproject.toml`. The package reads it back with `importlib.metadata`.
- Keep one top-level package under `src/`, named after the distribution, and nothing else there. hatchling ships only that one, so any other module or package would work in the editable environment, escape the import contracts and be missing from images.
- Keep tool settings in the root `pyproject.toml` only: no `[tool.ruff]`, `[tool.mypy]` or `[tool.pytest]` table in the member's `pyproject.toml`, and no `ruff.toml`, `.ruff.toml`, `pytest.ini`, `mypy.ini`, `setup.cfg`, `tox.ini` or second `pyproject.toml` anywhere in the project. ruff stops at the nearest config it finds, so a member's own would silently replace the shared rules.
- Depend on `governor-testkit` only from a dev dependency group, never from `[project] dependencies`.

`make imports` (and so CI) rejects a project that breaks any of the last three rules.

## Adding a service

Services, and any other project that ships an image (such as a domain's tool server), start from the service template:

```sh
uv run python scripts/workspace.py new service services/engine
uv sync --all-packages
make images PROJECTS=services/engine   # builds mr-governor/engine:dev
scripts/check-image.sh mr-governor/engine:dev
```

The Dockerfile builds from the repository root (so uv can install workspace dependencies from `uv.lock`), installs only that service and its dependencies into a virtual environment, and copies that environment into a slim Python 3.14 image that runs as an unprivileged user (uid 10001). Its `HEALTHCHECK` expects `GET /healthz` on `$PORT` (8080 by default) to answer 2xx over HTTP, and ignores any proxy settings. The template's placeholder server does only that: replace it, keep the health endpoint, listen on all interfaces (many servers default to loopback), and override the `HEALTHCHECK` if the service serves only HTTPS. `scripts/check-image.sh` checks a local image: it EXPOSEs `$PORT`, it becomes healthy with proxy variables pointing at a dead proxy, `/healthz` also answers from outside the container on the port published to the host's loopback, it does not run as root, and it exits cleanly on `SIGTERM`. `.dockerignore` at the root is an allowlist at the top level: the build context holds only the root `pyproject.toml`, `.gitignore` (hatchling reads it, so wheels leave out gitignored files), `uv.lock`, `.python-version` and the member projects. Inside the projects it leaves out virtual environments, caches and `.env` files, but any other untracked file still reaches the build stage, so keep secrets outside the repository.

## Import contracts

`.importlinter` is generated from the workspace members by `scripts/workspace.py`, so a new project is covered as soon as it exists. It holds the rules of architecture section 9:

- `governor_core` imports nothing else in the workspace.
- Only tests import `governor_testkit`: no project's own code may.
- Adapters and domains import only `governor_core` and `governor_mcp_kit`: not each other, not the testkit, the runtime, services or apps. This contract appears once the first adapter or domain exists.

The contracts cover the packages under each project's `src/`, not its tests, so tests may import `governor-testkit`. CI fails if `.importlinter` is stale; run `make contracts` to regenerate it. To add a contract, add it to `_contracts` in `scripts/workspace.py`.

## Spikes

`spikes/` holds throwaway, standalone projects, each with its own `pyproject.toml` and environment (run `uv sync` inside the spike's directory). They are not workspace members, and ruff, mypy, pytest, import-linter and pre-commit all skip them.

## Troubleshooting

- **"Workspace member ... is missing a pyproject.toml".** uv treats every directory that matches a member glob (such as `adapters/*`) as a member, unless it holds only ignored files. Switching to a branch that lacks a project can leave its directory behind with an untracked file in it. Delete that directory. (`make imports` ignores a leftover package directory under `src/` that holds only `__pycache__/`.)

## Upgrading tools

- **Developer tools** are pinned exactly in the root `pyproject.toml` (`[dependency-groups] dev`). Change the pin, run `uv lock`, and fix whatever the new version reports.
- **uv** is pinned in places that move together: `UV_VERSION` in each of `.github/workflows/ci.yml`, `images.yml`, `policy.yml`, `compose.yml` and `live.yml`, `UV_IMAGE` in `templates/service/Dockerfile` (and each service's copy), and the `required-version` floor in the root `pyproject.toml`.
- **GitHub Actions** are pinned by commit SHA, with the release tag in a comment.
- **pre-commit hooks** from other repositories are pinned by SHA; ruff, mypy and import-linter run from the workspace environment, so `uv.lock` pins them.
