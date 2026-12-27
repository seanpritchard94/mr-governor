"""Workspace helpers: create a project from a template, and keep the import contracts in step.

Usage (from the repository root):

    uv run python scripts/workspace.py new package adapters/monitor-phoenix
    uv run python scripts/workspace.py new service services/engine
    uv run python scripts/workspace.py contracts          # rewrite .importlinter
    uv run python scripts/workspace.py contracts --check  # fail if it is stale
    uv run python scripts/workspace.py contract-suites    # every adapter runs a port contract suite

The members come from `[tool.uv.workspace]` in the root pyproject.toml, and the
import contracts (architecture section 9) are generated from them, so a new
project is covered as soon as it exists. Generating them also checks the rules
every member must follow (see `_member_problems`). To add a contract, add it
to `_contracts` below and run `make contracts`.
"""

from __future__ import annotations

import argparse
import difflib
import fnmatch
import re
import shutil
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "templates"
CONTRACTS_FILE = ROOT / ".importlinter"
CORE = "governor_core"
MCP_KIT = "governor_mcp_kit"
TESTKIT = "governor_testkit"
LAYERED_GROUPS = ("adapters", "domains")
PATH_PLACEHOLDER = "<group>/<name>"
KEBAB = re.compile(r"^[a-z][a-z0-9]*(-[a-z0-9]+)*$")
# Local clutter that must never be copied out of a template (the templates
# hold no dotfiles, so this also covers a stray .venv, caches and .DS_Store).
TEMPLATE_IGNORE = shutil.ignore_patterns(".*", "__pycache__", "*.py[cod]", "*.egg-info")
# Tool settings live only in the root pyproject.toml: ruff stops at the nearest
# config it finds, and pytest run inside a member would use the member's.
# (mypy reads only the working directory's config, so a member's is inert.)
ROOT_ONLY_TOOLS = ("ruff", "mypy", "pytest")
# Files ruff or pytest read whatever they hold.
TOOL_CONFIG_FILES = (
    "ruff.toml",
    ".ruff.toml",
    "pytest.toml",
    ".pytest.toml",
    "pytest.ini",
    ".pytest.ini",
)
# Files they read only when a section is present: (name, section headers).
TOOL_CONFIG_SECTIONS = (("tox.ini", ("[pytest]",)), ("setup.cfg", ("[tool:pytest]",)))
# Directories a member may hold that are never its own files.
LOCAL_DIRS = (".venv", "venv", "env", "ENV", "__pycache__", "node_modules")


@dataclass(frozen=True)
class Member:
    group: str
    path: str
    module: str


# Any: TOML documents are untyped nested tables; callers read known keys.
TomlTable = dict[str, Any]


def _load_toml(path: Path) -> TomlTable:
    with path.open("rb") as f:
        return tomllib.load(f)


def _workspace() -> tuple[list[str], list[str]]:
    """The member and exclude globs of the root pyproject.toml."""
    workspace = _load_toml(ROOT / "pyproject.toml")["tool"]["uv"]["workspace"]
    return list(workspace["members"]), list(workspace.get("exclude", []))


def groups() -> list[str]:
    """The top-level directories that hold workspace members (packages, adapters, ...)."""
    member_globs, _ = _workspace()
    return [pattern.split("/", 1)[0] for pattern in member_globs]


def _is_leftover(entry: Path) -> bool:
    """True for a directory holding only bytecode, as a branch switch can leave behind."""
    if not entry.is_dir():
        return False
    files = [f for f in entry.rglob("*") if f.is_file()]
    return all("__pycache__" in f.parts or f.suffix in (".pyc", ".pyo") for f in files)


def _own_files(project_dir: Path, name: str) -> list[Path]:
    """Files called name in the project, outside hidden and local directories."""
    return [
        f
        for f in project_dir.rglob(name)
        if not any(
            part.startswith(".") or part in LOCAL_DIRS
            for part in f.relative_to(project_dir).parts[:-1]
        )
    ]


def _tool_config_files(project_dir: Path) -> list[str]:
    """Config files in the member, other than its own pyproject.toml, that ruff or pytest would read."""
    found = [f for name in TOOL_CONFIG_FILES for f in _own_files(project_dir, name)]
    for name, headers in TOOL_CONFIG_SECTIONS:
        for f in _own_files(project_dir, name):
            lines = {line.strip() for line in f.read_text(errors="replace").splitlines()}
            if lines & set(headers):
                found.append(f)
    for f in _own_files(project_dir, "pyproject.toml"):
        if f.parent != project_dir and set(ROOT_ONLY_TOOLS) & _load_toml(f).get("tool", {}).keys():
            found.append(f)
    return sorted(f.relative_to(project_dir).as_posix() for f in found)


def _requirement_name(requirement: str) -> str:
    match = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", requirement.strip())
    return re.sub(r"[-_.]+", "-", match.group(0)).lower() if match else ""


def _member_problems(path: str, project_dir: Path, pyproject: TomlTable) -> list[str]:
    """What is wrong with one member, so CI can say it before an image breaks."""
    problems = []
    dist = str(pyproject.get("project", {}).get("name", ""))
    module = dist.replace("-", "_")
    # hatchling ships only src/<distribution name>/: any other module or
    # package under src/ would import in the editable venv, escape the import
    # contracts and be missing from images.
    src = project_dir / "src"
    entries = sorted(
        e.name
        for e in (src.iterdir() if src.is_dir() else ())
        if not e.name.startswith(".") and e.name != "__pycache__" and not _is_leftover(e)
    )
    if entries != [module] or not (src / module / "__init__.py").is_file():
        problems.append(f"src/ must hold exactly one package, {module}/, but holds {entries}")
    tools = pyproject.get("tool", {})
    for tool in ROOT_ONLY_TOOLS:
        if tool in tools:
            problems.append(f"[tool.{tool}] belongs in the root pyproject.toml only")
    for config in _tool_config_files(project_dir):
        problems.append(f"{config}: tool settings belong in the root pyproject.toml only")
    project = pyproject.get("project", {})
    runtime = [*project.get("dependencies", [])]
    for extra in project.get("optional-dependencies", {}).values():
        runtime += extra
    if module != TESTKIT and "governor-testkit" in map(_requirement_name, runtime):
        problems.append("governor-testkit may only be a dev dependency (only tests import it)")
    return [f"{path}: {problem}" for problem in problems]


def _group_problems() -> list[str]:
    """Each group must be collected by pytest and admitted to the image build context."""
    problems = []
    pytest = _load_toml(ROOT / "pyproject.toml").get("tool", {}).get("pytest", {})
    testpaths = pytest.get("ini_options", pytest).get("testpaths", [])
    dockerfile_ignore = ROOT / ".dockerignore"
    dockerignore = dockerfile_ignore.read_text().splitlines() if dockerfile_ignore.is_file() else []
    for group in groups():
        if f"{group}/*/tests" not in testpaths:
            problems.append(f"pyproject.toml: [tool.pytest] testpaths lacks {group}/*/tests")
        if f"!{group}/" not in dockerignore:
            problems.append(f".dockerignore: lacks !{group}/")
    return problems


def members() -> list[Member]:
    """Every workspace member, with its single top-level package."""
    member_globs, exclude_globs = _workspace()
    found, problems = [], _group_problems()
    for pattern in member_globs:
        for pyproject_file in sorted(ROOT.glob(f"{pattern}/pyproject.toml")):
            path = pyproject_file.parent.relative_to(ROOT).as_posix()
            if any(fnmatch.fnmatch(path, ex) for ex in exclude_globs):
                continue
            pyproject = _load_toml(pyproject_file)
            problems += _member_problems(path, pyproject_file.parent, pyproject)
            module = str(pyproject.get("project", {}).get("name", "")).replace("-", "_")
            found.append(Member(path.split("/", 1)[0], path, module))
    if problems:
        sys.exit("\n".join(problems))
    return found


def _contracts(all_modules: list[str], layered: list[str]) -> list[tuple[str, str, list[str]]]:
    """(id, name, option lines) for each contract."""
    contracts = [
        (
            "core-is-independent",
            f"{CORE} imports nothing else in the workspace",
            ["type = forbidden", f"source_modules = {CORE}", "forbidden_modules = *"],
        )
    ]
    if MCP_KIT in all_modules:
        others = [m for m in all_modules if m not in (CORE, MCP_KIT)]
        if others:
            contracts.append(
                (
                    "mcp-kit-imports-only-core",
                    f"{MCP_KIT} imports only {CORE} from the workspace",
                    [
                        "type = forbidden",
                        f"source_modules = {MCP_KIT}",
                        "forbidden_modules =",
                        *(f"    {m}" for m in others),
                    ],
                )
            )
    if TESTKIT in all_modules:
        contracts.append(
            (
                "only-tests-import-testkit",
                f"Only tests import {TESTKIT}",
                ["type = forbidden", "source_modules = *", f"forbidden_modules = {TESTKIT}"],
            )
        )
    if layered:
        forbidden = [m for m in all_modules if m not in (CORE, MCP_KIT)]
        contracts.append(
            (
                "adapters-and-domains",
                f"Adapters and domains import only {CORE} and {MCP_KIT}",
                [
                    "type = forbidden",
                    "source_modules =",
                    *(f"    {m}" for m in layered),
                    "forbidden_modules =",
                    *(f"    {m}" for m in forbidden),
                ],
            )
        )
    return contracts


def render_contracts() -> str:
    found = members()
    all_modules = sorted(member.module for member in found)
    if len(set(all_modules)) != len(all_modules):
        sys.exit(f"two workspace members share a top-level package: {all_modules}")
    layered = sorted(member.module for member in found if member.group in LAYERED_GROUPS)
    lines = [
        "# Generated by `make contracts` (scripts/workspace.py) from the workspace",
        "# members. Do not edit by hand: change scripts/workspace.py instead.",
        "",
        "[importlinter]",
        "root_packages =",
        *(f"    {m}" for m in all_modules),
    ]
    if not layered:
        lines += [
            "",
            "# The adapters-and-domains contract is added when the first project",
            "# exists under adapters/ or domains/.",
        ]
    for contract_id, name, options in _contracts(all_modules, layered):
        lines += ["", f"[importlinter:contract:{contract_id}]", f"name = {name}", *options]
    return "\n".join(lines) + "\n"


def cmd_contracts(check: bool) -> int:
    expected = render_contracts()
    current = CONTRACTS_FILE.read_text(encoding="utf-8") if CONTRACTS_FILE.exists() else ""
    if current == expected:
        return 0
    if check:
        diff = difflib.unified_diff(
            current.splitlines(keepends=True),
            expected.splitlines(keepends=True),
            ".importlinter (committed)",
            ".importlinter (expected)",
        )
        sys.stdout.writelines(diff)
        print("\n.importlinter is out of date with the workspace members: run `make contracts`.")
        return 1
    CONTRACTS_FILE.write_text(expected, encoding="utf-8")
    print(f"Wrote {CONTRACTS_FILE.relative_to(ROOT)}")
    return 0


CONTRACT_SUITES = "governor_testkit.contracts"


def contract_suite_problems(found: list[Member]) -> list[str]:
    """Adapters and domain packs that run no port contract suite (CLAUDE.md, Testing).

    Each must have a test module under its tests/contract/ that imports a
    suite from the testkit. The suites themselves check that the adapter
    passes; this only checks that one is wired up.
    """
    problems = []
    for member in found:
        if member.group not in LAYERED_GROUPS:
            continue
        contract_dir = ROOT / member.path / "tests" / "contract"
        modules = sorted(contract_dir.glob("test_*.py")) if contract_dir.is_dir() else []
        if not any(CONTRACT_SUITES in m.read_text(encoding="utf-8") for m in modules):
            problems.append(
                f"{member.path}: no tests/contract/test_*.py runs a suite from {CONTRACT_SUITES}"
            )
    return problems


def cmd_contract_suites() -> int:
    problems = contract_suite_problems(members())
    if problems:
        print("\n".join(problems))
        return 1
    return 0


def template_kinds() -> list[str]:
    return sorted(p.parent.name for p in TEMPLATES.glob("*/pyproject.toml"))


def cmd_new(kind: str, dest: str, name: str | None) -> int:
    group, _, dir_name = dest.strip("/").partition("/")
    if group not in groups() or not KEBAB.match(dir_name):
        sys.exit(f"destination must be <group>/<kebab-name> with group in {', '.join(groups())}")
    target = ROOT / group / dir_name
    if target.exists():
        sys.exit(f"{dest} already exists")
    dist = name or (dir_name if dir_name.startswith("governor-") else f"governor-{dir_name}")
    if not KEBAB.match(dist):
        sys.exit(f"invalid distribution name: {dist}")
    module = dist.replace("-", "_")
    if any(member.module == module for member in members()):
        sys.exit(f"another workspace member already provides {module}: pass --name")

    # The template's own names are the placeholders.
    template = TEMPLATES / kind
    dist_placeholder = str(_load_toml(template / "pyproject.toml")["project"]["name"])
    module_placeholder = dist_placeholder.replace("-", "_")
    replacements = {
        dist_placeholder: dist,
        module_placeholder: module,
        PATH_PLACEHOLDER: f"{group}/{dir_name}",
    }
    pattern = re.compile("|".join(map(re.escape, sorted(replacements, key=len, reverse=True))))

    # Build the project in a scratch directory, so a failure leaves nothing
    # half-made inside the workspace.
    with tempfile.TemporaryDirectory() as scratch:
        staged = Path(scratch) / dir_name
        shutil.copytree(template, staged, ignore=TEMPLATE_IGNORE)
        (staged / "src" / module_placeholder).rename(staged / "src" / module)
        for path in sorted(staged.rglob("*")):
            if path.is_file():
                try:
                    text = path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    sys.exit(f"{path.relative_to(staged)} in templates/{kind} is not UTF-8 text")
                path.write_text(pattern.sub(lambda m: replacements[m.group(0)], text), "utf-8")
        shutil.move(staged, target)

    print(f"Created {group}/{dir_name} ({dist}, import name {module}).")
    cmd_contracts(check=False)
    if group in LAYERED_GROUPS:
        print(f"Add tests/contract/ running its port's suite from {CONTRACT_SUITES}.")
    print("Next: run `uv sync --all-packages` (it updates uv.lock), then `make build`.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    sub = parser.add_subparsers(dest="command", required=True)
    new = sub.add_parser("new", help="create a project from a template")
    new.add_argument("kind", choices=template_kinds())
    new.add_argument("dest", help="<group>/<name>, for example adapters/monitor-phoenix")
    new.add_argument("--name", help="distribution name (default: governor-<name>)")
    contracts = sub.add_parser("contracts", help="regenerate .importlinter")
    contracts.add_argument("--check", action="store_true", help="fail instead of writing")
    sub.add_parser("contract-suites", help="check every adapter and domain runs a contract suite")
    args = parser.parse_args(argv)
    if args.command == "new":
        return cmd_new(args.kind, args.dest, args.name)
    if args.command == "contract-suites":
        return cmd_contract_suites()
    return cmd_contracts(args.check)


if __name__ == "__main__":
    raise SystemExit(main())
