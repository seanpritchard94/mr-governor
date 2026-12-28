"""``mrg policy compile``: write each domain's gateway policy, offline (plan 2.2).

It resolves every installed domain pack's lifecycle the way the engine does
(``resolve_domain``: goal roles expanded, the engine role given its
control-plane and declared tools, every role checked against the domain's
tool catalog), takes each agent role's budgets, and writes what the policy
compiler produces under ``<out>/<domain>/``::

    mrg policy compile                     # every domain, into infra/agentgateway/policy
    mrg policy compile --domain example
    mrg policy compile --check             # exit 1 if a checked-in file is stale

It reads no network and no settings: only the installed packages. ``--check``
is what CI runs (``make policy-check``), so a lifecycle change that is not
recompiled fails the build.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import TextIO

from governor_core.engine import resolve_domain
from governor_core.ports.domain import DOMAIN_PORT, DomainPack
from governor_core.ports.policy_compiler import CompiledPolicy, PolicyCompiler
from governor_core.registry import Registry
from governor_gateway_agentgateway import AgentgatewayPolicyCompiler

__all__ = ["DEFAULT_OUT", "compile_domain", "compile_policies"]

DEFAULT_OUT = Path("infra/agentgateway/policy")
"""Where the compose stack's gateway reads its compiled policy, relative to the repository root."""


def compile_domain(domain: DomainPack, compiler: PolicyCompiler) -> CompiledPolicy:
    """The domain's compiled policy: the engine's resolved roles and each role's budgets."""
    resolved = resolve_domain(domain)
    return compiler.compile(resolved.policy, resolved.role_budgets())


def _target(out: Path, domain: str, name: str) -> Path:
    parts = PurePosixPath(name).parts
    if not parts or any(part in ("", ".", "..") for part in parts) or name.startswith("/"):
        raise ValueError(f"the compiler produced an unsafe file name {name!r}")
    return out.joinpath(domain, *parts)


def compile_policies(
    out: Path,
    *,
    domains: Sequence[str] = (),
    check: bool = False,
    registry: Registry[DomainPack] | None = None,
    compiler: PolicyCompiler | None = None,
    stdout: TextIO,
) -> list[Path]:
    """Compile each domain (every installed one when ``domains`` is empty) into ``out``.

    Returns the files that were stale. With ``check``, nothing is written.
    """
    registry = registry or Registry(DOMAIN_PORT)
    compiler = compiler or AgentgatewayPolicyCompiler()
    stale: list[Path] = []
    for name in domains or registry.names():
        domain = registry.create(name)
        for file_name, text in sorted(compile_domain(domain, compiler).files.items()):
            path = _target(out, domain.name, file_name)
            current = path.read_text("utf-8") if path.is_file() else None
            if current == text:
                continue
            stale.append(path)
            if check:
                print(f"stale: {path}", file=stdout)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, "utf-8")
            print(f"wrote {path}", file=stdout)
    return stale
