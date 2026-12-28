"""``mrg policy compile``: write each domain's gateway policy, offline (plan 2.2).

It resolves every installed domain pack's lifecycle the way the engine does
(``resolve_domain``: goal roles expanded, the engine role given its
control-plane and declared tools, every role checked against the domain's
tool catalog), takes each agent role's budgets, and writes what the policy
compiler produces under ``<out>/<domain>/``::

    mrg policy compile                     # every domain, into infra/agentgateway/policy
    mrg policy compile --domain example
    mrg policy compile --check             # exit 1 if a checked-in file is stale

When every domain is compiled it also writes ``<out>/model-catalog.json``,
the gateway's cost configuration, from the core's model catalog (plan 3.3).

It reads no network and no settings: only the installed packages. ``--check``
is what CI runs (``make policy-check``), so a lifecycle change that is not
recompiled fails the build.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from governor_core.engine import resolve_domain
from governor_core.model_catalog import ModelCatalog, default_model_catalog
from governor_core.ports.domain import DOMAIN_PORT, DomainPack
from governor_core.ports.policy_compiler import CompiledPolicy, PolicyCompiler
from governor_core.registry import Registry
from governor_gateway_agentgateway import (
    COST_CATALOG_FILE,
    AgentgatewayPolicyCompiler,
    compile_cost_catalog,
)
from governor_mrg_cli.paths import safe_join

__all__ = ["DEFAULT_OUT", "compile_domain", "compile_policies"]

DEFAULT_OUT = Path("infra/agentgateway/policy")
"""Where the compose stack's gateway reads its compiled policy, relative to the repository root."""


def compile_domain(domain: DomainPack, compiler: PolicyCompiler) -> CompiledPolicy:
    """The domain's compiled policy: the engine's resolved roles and each role's budgets."""
    resolved = resolve_domain(domain)
    return compiler.compile(resolved.policy, resolved.role_budgets())


def compile_policies(
    out: Path,
    *,
    domains: Sequence[str] = (),
    check: bool = False,
    registry: Registry[DomainPack] | None = None,
    compiler: PolicyCompiler | None = None,
    catalog: ModelCatalog | None = None,
    stdout: TextIO,
) -> list[Path]:
    """Compile each domain (every installed one when ``domains`` is empty) into ``out``.

    Returns the files that were stale: changed, missing, or (when every
    domain is compiled) a compiled file under ``out/<dir>/`` that no installed
    domain produces, such as a removed domain's. With ``check``, nothing is written or
    removed.
    """
    registry = registry or Registry(DOMAIN_PORT)
    compiler = compiler or AgentgatewayPolicyCompiler()
    stale: list[Path] = []
    produced: set[Path] = set()
    names: set[Path] = set()

    def emit(path: Path, text: str) -> None:
        current = path.read_text("utf-8") if path.is_file() else None
        if current == text:
            return
        stale.append(path)
        if check:
            print(f"stale: {path}", file=stdout)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, "utf-8")
        print(f"wrote {path}", file=stdout)

    for name in domains or registry.names():
        domain = registry.create(name)
        for file_name, text in sorted(compile_domain(domain, compiler).files.items()):
            path = safe_join(out / domain.name, file_name)
            produced.add(path)
            names.add(path.relative_to(out / domain.name))
            emit(path, text)
    if not domains:
        emit(out / COST_CATALOG_FILE, compile_cost_catalog(catalog or default_model_catalog()))
    if not domains and out.is_dir():
        # Only files the compiler names, one directory down: `--out` may be any
        # directory, and nothing else in it is ours to judge or remove.
        candidates = {d / n for d in out.iterdir() if d.is_dir() for n in names}
        for path in sorted(p for p in candidates if p.is_file() and p not in produced):
            stale.append(path)
            if check:
                print(f"stale: {path} (no installed domain produces it)", file=stdout)
                continue
            path.unlink()
            print(f"removed {path}", file=stdout)
    return stale
