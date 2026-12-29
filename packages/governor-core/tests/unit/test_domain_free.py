"""The core and the shared services hold no domain's vocabulary (plan 8.4).

import-linter already keeps every domain package out of the core's imports.
This test catches the other way a domain leaks in: by name. It reads every
domain pack's lifecycle in the workspace and collects the words only that
domain owns (its id, phases, roles, targets, tools, triggers, tiers and
``domain_config`` keys, plus a few words each domain's data is made of), then
walks the code of the shared projects and fails on any identifier, or any
string literal that is a name rather than prose, that is one of them.

Names are matched with their case, and attribute names are not read (a
``client.fetch`` or ``asyncio.gather`` is another object's API, not a domain
name). Docstrings, comments and prose strings (a literal with whitespace) are
not read either: naming ``ds-tools`` as an example in a docstring is documentation, and
the scan would otherwise flag every "for example". A literal such as
``"ds-tools/fit"`` or ``"below_threshold"`` is code, and is flagged.

Decision record 0026 lists the leaks the research domain found. Both lived
in configuration (the Makefile and the launcher's options), which this scan
does not read: their own tests cover them. This test catches a leak by name
in Python code, and import-linter a leak by import.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest

from governor_core.engine.profile import (
    CANCEL_JOBS,
    LOAD_CHECKPOINT,
    OPEN_VISIT,
    SAVE_CHECKPOINT,
)
from governor_core.lifecycle import LifecycleSchema, load_lifecycle
from governor_core.memory import MEMORY_TARGET, RECALL_MEMORY, REMEMBER

ROOT = Path(__file__).resolve().parents[4]

NOT_SCANNED = {"packages/governor-testkit"}
"""The testkit's reference pack and fakes mirror GOVERNOR's scenarios by
design and serve tests only."""

SHARED_PROJECTS = tuple(
    str(p.parent.relative_to(ROOT))
    for group in ("packages", "adapters", "services", "apps")
    for p in sorted((ROOT / group).glob("*/pyproject.toml"))
    if str(p.parent.relative_to(ROOT)) not in NOT_SCANNED
)
"""Every workspace project no domain owns (``domains/*`` are the domains'),
found from the workspace layout, so a new shared service is scanned too."""

DOMAIN_DATA_WORDS = {
    "data-science": {"dataset", "target_col", "best_model", "metric"},
    "example": {"corpus", "citation", "key_points"},
}
"""Words a domain's data is made of that its lifecycle does not spell out."""

CORE_WORDS = {
    # The core's own default success trigger (LifecycleSchema.success_trigger).
    str(LifecycleSchema.model_fields["success_trigger"].default),
    # Goals and their tool lists are a core feature (architecture 7.3); data
    # science's domain_config names its goals under this key.
    "goals",
    # A goal's prompt overrides (EngineProfile.goal_prompts), a core feature
    # too; data science's goals list theirs under this key.
    "prompts",
    # The core's control-plane tools, and the MCP kit's job-status tool, which
    # every kit server serves (plan 1.1).
    OPEN_VISIT,
    CANCEL_JOBS,
    SAVE_CHECKPOINT,
    LOAD_CHECKPOINT,
    "get_job_status",
    # Learned memory is a core feature (plan 4): its target and tools are the
    # core's (governor_core.memory), which every domain's roles may hold.
    MEMORY_TARGET,
    RECALL_MEMORY.tool,
    REMEMBER.tool,
}
"""Words a lifecycle uses that belong to the core, not to the domain."""

SHARED_WORDS = {
    # The core's decision answers are read by governor_core.decisions.read_answer
    # (plan 5.4); the research library's read_answer tool is unrelated.
    "read_answer",
    # A labelled dataset is what calibration (plan 5.4) and memory backfill's
    # source description (plan 4.6) name; data science's own data words stay
    # target_col, best_model and metric.
    "dataset",
}
"""Words a domain owns that shared code also uses, for something of its own."""

_NAME = re.compile(r"[A-Za-z0-9_.-]+")
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_-]*(/[A-Za-z][A-Za-z0-9_]*)?")


def _lifecycles() -> dict[str, LifecycleSchema]:
    found: dict[str, LifecycleSchema] = {}
    for path in sorted((ROOT / "domains").glob("*/src/**/lifecycle.yaml")):
        schema = load_lifecycle(path)
        found[schema.domain] = schema
    return found


def _vocabulary(schema: LifecycleSchema) -> set[str]:
    words = {schema.domain, *schema.model_tiers, *schema.roles}
    for phase in schema.phases:
        words |= {phase.id, *phase.triggers}
    targets = {tool.target for role in schema.roles.values() for tool in role.plain_tools}
    for role in schema.roles.values():
        words |= {tool.tool for tool in role.plain_tools}
    # domain_config is the domain's own shape: its keys and names (goal tool
    # lists, metric names) are its vocabulary, prompt paths and prose are not.
    for text in _strings(schema.domain_config):
        if not _WORD.fullmatch(text):
            continue
        target, _, tool = text.partition("/")
        if not tool:
            words.add(text)
        elif target in targets:
            words.add(tool)
    words |= targets
    words |= DOMAIN_DATA_WORDS.get(schema.domain, set())
    return {w for w in words if w not in CORE_WORDS | SHARED_WORDS}


def _strings(value: object) -> Iterator[str]:
    """Every string in a ``domain_config`` value, at any depth (keys included)."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _strings(key)
            yield from _strings(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _strings(item)


def _names(tree: ast.AST) -> Iterator[tuple[int, str]]:
    """Each identifier, and each token of a string literal that is not prose."""
    prose = {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        match node:
            case ast.Constant(value=str() as text) if id(node) not in prose:
                if not any(c.isspace() for c in text):
                    for token in _NAME.findall(text):
                        yield line, token
                        yield from ((line, part) for part in token.split("/") if part)
            case ast.Name(id=name) | ast.arg(arg=name):
                yield line, name
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                yield line, name
            case ast.ClassDef(name=name) | ast.keyword(arg=str() as name):
                yield line, name
            case ast.alias(name=name):
                yield line, name
            case _:
                pass


def test_every_shared_project_is_scanned() -> None:
    assert {"packages/governor-core", "services/engine", "adapters/launcher-docker"} <= set(
        SHARED_PROJECTS
    )
    assert not any(p.startswith("domains/") for p in SHARED_PROJECTS)


def test_every_domain_pack_in_the_workspace_is_scanned() -> None:
    lifecycles = _lifecycles()
    assert set(lifecycles) >= {"data-science", "example"}
    assert {"ds-tools", "fit_xgboost", "below_threshold", "balanced_accuracy"} <= _vocabulary(
        lifecycles["data-science"]
    )
    assert {"library", "fetch", "revise", "Gather"} <= _vocabulary(lifecycles["example"])


@pytest.mark.parametrize("project", SHARED_PROJECTS)
def test_shared_code_names_no_domain(project: str) -> None:
    owners: dict[str, str] = {}
    for domain, schema in _lifecycles().items():
        for word in _vocabulary(schema):
            owners[word] = domain
    hits = []
    sources = sorted((ROOT / project / "src").rglob("*.py"))
    assert sources, f"{project} has no Python sources under src/ to scan"
    for path in sources:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for line, name in _names(tree):
            owner = owners.get(name)
            if owner is not None:
                hits.append(f"{path.relative_to(ROOT)}:{line}: {name!r} ({owner})")
    assert hits == [], "shared code names a domain's vocabulary:\n" + "\n".join(sorted(set(hits)))


def test_the_scan_catches_a_leak() -> None:
    tree = ast.parse(
        '"""Docs may say ds-tools."""\n'
        'STUCK = "below_threshold"\n'
        'TOOL = "library/check_answer"\n'
        "def f(target_col: str) -> str:\n"
        '    return "the metric is fine"\n'
    )
    names = {name for _, name in _names(tree)}
    assert {"below_threshold", "check_answer", "library", "target_col"} <= names
    assert "ds-tools" not in names and "metric" not in names
    # Another object's API is not a domain name.
    assert "gather" not in {n for _, n in _names(ast.parse("asyncio.gather(a())"))}
