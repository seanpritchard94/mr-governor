# Contributing

mr-governor is a `uv` workspace on Python 3.12 (architecture section 9). Every directory under `packages/`, `adapters/`, `services/`, `domains/` and `apps/` that holds a `pyproject.toml` is a workspace member: its own project, with its own version, dependencies and tests, and its own Dockerfile when it runs as a container.

## Setup

You need `uv` 0.11.21 or later, `make` and Docker. uv installs Python 3.12 if it is missing.

```sh
uv sync                        # every workspace member, plus the developer tools
uv run pre-commit install      # optional: ruff on each commit, mypy and import-linter on push
```

The workspace root is not a package, so `uv sync` installs every member in editable mode into one `.venv`. `uv sync` also updates `uv.lock` when a `pyproject.toml` changed. The `make` targets, like CI, refuse a stale `uv.lock` instead of rewriting it, so run `uv sync` (or `uv lock`) after changing dependencies.

## Running the checks

`make check` runs everything in CI's "Lint, types and tests" job. Each target is a thin wrapper:

| Target | Runs |
|--------|------|
| `make ruff` | `uv run ruff check .` |
| `make format-check` | `uv run ruff format --check .` (`make fmt` fixes lint and formatting) |
| `make imports` | checks `.importlinter` is current, then `uv run lint-imports` |
| `make typecheck` | `uv run mypy` in strict mode, over `scripts/`, then once per project (`PROJECTS="a b"` limits it) |
| `make test` | `uv run pytest` (`make test-unit` and `make test-contract` split it as CI does) |
| `make images` | `docker build` of every project's Dockerfile, from the repository root |

mypy runs once per project because test module names repeat across projects (every project can have `tests/unit/test_version.py`), and mypy needs module names to be unique within a run. Within a project, `explicit_package_bases` names test modules from the project root (`tests.unit.test_x`, `tests.contract.test_x`), so test directories need no `__init__.py` and suites may reuse file names. pytest uses `--import-mode=importlib` for the same reasons.

CI (`.github/workflows/ci.yml`) runs on every pull request and on pushes to `main`, in two parallel jobs:

- **Lint, types and tests:** ruff, ruff format, the import contracts, mypy, the unit tests and the contract suites.
- **Templates and container images:** creates an adapter and a service from the templates in its throwaway checkout and checks them (lint, types, tests, import contracts), builds every project's Dockerfile, checks the template service's image with `scripts/check-image.sh`, and finally checks that each import contract breaks when its rule is broken.

`make ruff` and `make format-check` lint `templates/` with everything else, but the templates are not workspace members, so only that CI job type-checks and tests them. To try a template change locally, create a project from it as below and run `make check`. Then delete the project and restore the files that creating it changed: `git checkout -- uv.lock .importlinter`.

## Adding a package

Create it from the template, then sync:

```sh
uv run python scripts/workspace.py new package adapters/monitor-phoenix
uv sync          # adds the member to uv.lock
make check
```

The script copies `templates/package/` (a `pyproject.toml`, a `src/` layout with a `py.typed` marker, and a unit test, leaving out caches and other local clutter), names the distribution `governor-<name>` and the import package `governor_<name>` (pass `--name` to choose another distribution name), and regenerates the import contracts. Commit the new directory, `uv.lock` and `.importlinter` together. You never edit the root `pyproject.toml` to add a package.

Inside the new project:

- Declare workspace dependencies twice: in `[project] dependencies`, and as `{ workspace = true }` under `[tool.uv.sources]`. The template already depends on `governor-core`.
- Put unit tests in `tests/unit/`. An adapter runs its port's contract suite from `governor-testkit` in `tests/contract/`; pytest marks those tests `contract` automatically, and CI runs them as their own step.
- Keep the version in `pyproject.toml`. The package reads it back with `importlib.metadata`.
- Keep one top-level package under `src/`, named after the distribution, and nothing else there. hatchling ships only that one, so any other module or package would work in the editable environment, escape the import contracts and be missing from images.
- Keep tool settings (`[tool.ruff]`, `[tool.mypy]`, `[tool.pytest]`) in the root `pyproject.toml` only. ruff stops at the nearest `[tool.ruff]` table, so a member's own table would silently replace the shared rules.
- Depend on `governor-testkit` only from a dev dependency group, never from `[project] dependencies`.

`make imports` (and so CI) rejects a project that breaks any of the last three rules.

## Adding a service

Services, and any other project that ships an image (such as a domain's tool server), start from the service template:

```sh
uv run python scripts/workspace.py new service services/engine
uv sync
docker build -f services/engine/Dockerfile -t mr-governor/engine:dev .
scripts/check-image.sh mr-governor/engine:dev
```

The Dockerfile builds from the repository root (so uv can install workspace dependencies from `uv.lock`), installs only that service and its dependencies into a virtual environment, and copies that environment into a slim Python 3.12 image that runs as an unprivileged user (uid 10001). Its `HEALTHCHECK` expects `GET /healthz` on `$PORT` (8080 by default) to answer 2xx over HTTP, and ignores any proxy settings. The template's placeholder server does only that: replace it, keep the health endpoint, listen on all interfaces (many servers default to loopback), and override the `HEALTHCHECK` if the service serves only HTTPS. `scripts/check-image.sh` checks a local image: it EXPOSEs `$PORT`, it becomes healthy with proxy variables pointing at a dead proxy, `/healthz` also answers from outside the container on the port published to the host's loopback, it does not run as root, and it exits cleanly on `SIGTERM`. `.dockerignore` at the root is an allowlist at the top level: the build context holds only the root `pyproject.toml`, `.gitignore` (hatchling reads it, so wheels leave out gitignored files), `uv.lock`, `.python-version` and the member projects. Inside the projects it leaves out virtual environments, caches and `.env` files, but any other untracked file still reaches the build stage, so keep secrets outside the repository.

## Import contracts

`.importlinter` is generated from the workspace members by `scripts/workspace.py`, so a new project is covered as soon as it exists. It holds the rules of architecture section 9:

- `governor_core` imports nothing else in the workspace.
- Only tests import `governor_testkit`: no project's own code may.
- Adapters and domains import only `governor_core` and `governor_mcp_kit`: not each other, not the testkit, the runtime, services or apps. This contract appears once the first adapter or domain exists.

The contracts cover the packages under each project's `src/`, not its tests, so tests may import `governor-testkit`. CI fails if `.importlinter` is stale; run `make contracts` to regenerate it. To add a contract, add it to `_contracts` in `scripts/workspace.py`.

## Spikes

`spikes/` holds throwaway, standalone projects, each with its own `pyproject.toml` and environment (run `uv sync` inside the spike's directory). They are not workspace members, and ruff, mypy, pytest, import-linter and pre-commit all skip them.

## Troubleshooting

- **"Workspace member ... is missing a pyproject.toml".** uv treats every directory that matches a member glob (such as `adapters/*`) as a member. Switching to a branch that lacks a project can leave its directory behind, holding only ignored files such as `__pycache__/`. Delete that directory.

## Upgrading tools

- **Developer tools** are pinned exactly in the root `pyproject.toml` (`[dependency-groups] dev`). Change the pin, run `uv lock`, and fix whatever the new version reports.
- **uv** is pinned in three places that move together: `UV_VERSION` in `.github/workflows/ci.yml`, `UV_IMAGE` in `templates/service/Dockerfile` (and each service's copy), and the `required-version` floor in the root `pyproject.toml`.
- **GitHub Actions** are pinned by commit SHA, with the release tag in a comment.
- **pre-commit hooks** from other repositories are pinned by SHA; ruff, mypy and import-linter run from the workspace environment, so `uv.lock` pins them.
