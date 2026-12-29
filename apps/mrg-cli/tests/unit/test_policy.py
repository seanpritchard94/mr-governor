"""``mrg policy compile`` (plan 2.2): offline, deterministic, and checked in CI."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
import yaml

from governor_core.engine import resolve_domain
from governor_core.ports.domain import DOMAIN_PORT
from governor_core.registry import Registry
from governor_gateway_agentgateway import GUARDRAILS_FILE, POLICIES_FILE
from governor_gateway_agentgateway.cel import QUALIFIED_TOOL, list_of
from governor_gateway_agentgateway.compiler import RUN_ENDPOINT_PREFIX, RUN_ENDPOINT_SUFFIX
from governor_launcher_docker.gateway import run_endpoint_path
from governor_mrg_cli.cli import run
from governor_mrg_cli.policy import DEFAULT_OUT, compile_policies

ROOT = Path(__file__).parents[4]
DOMAINS = {"data-science", "example"}


def _mrg(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = run(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_the_checked_in_policy_is_current() -> None:
    # The same check `make policy-check` runs: a lifecycle change must be recompiled.
    assert compile_policies(ROOT / DEFAULT_OUT, check=True, stdout=io.StringIO()) == []


def test_compile_writes_one_directory_per_installed_domain(tmp_path: Path) -> None:
    code, out, _ = _mrg("policy", "compile", "--out", str(tmp_path))
    assert code == 0, out
    assert {p.name for p in tmp_path.iterdir() if p.is_dir()} == DOMAINS
    # The gateway's cost catalog (plan 3.3), beside the domains.
    assert (tmp_path / "model-catalog.json").read_text("utf-8") == (
        ROOT / DEFAULT_OUT / "model-catalog.json"
    ).read_text("utf-8")
    for domain in DOMAINS:
        assert (tmp_path / domain / POLICIES_FILE).read_text("utf-8") == (
            ROOT / DEFAULT_OUT / domain / POLICIES_FILE
        ).read_text("utf-8")


def test_check_reports_a_stale_file_and_writes_nothing(tmp_path: Path) -> None:
    assert _mrg("policy", "compile", "--out", str(tmp_path))[0] == 0
    stale = tmp_path / "example" / POLICIES_FILE
    stale.write_text("# edited by hand\n", "utf-8")
    code, out, _ = _mrg("policy", "compile", "--out", str(tmp_path), "--check")
    assert code == 1
    assert f"stale: {stale}" in out and "make policy" in out
    assert stale.read_text("utf-8") == "# edited by hand\n"
    assert _mrg("policy", "compile", "--out", str(tmp_path), "--domain", "example")[0] == 0
    assert _mrg("policy", "compile", "--out", str(tmp_path), "--check")[0] == 0


def test_a_missing_file_is_stale_too(tmp_path: Path) -> None:
    code, out, _ = _mrg("policy", "compile", "--out", str(tmp_path), "--check")
    assert code == 1 and not any(tmp_path.iterdir())


def test_an_unknown_domain_is_a_usage_error(tmp_path: Path) -> None:
    code, _, err = _mrg("policy", "compile", "--out", str(tmp_path), "--domain", "nope")
    assert code == 2 and "nope" in err


def test_the_compiled_rules_come_from_the_engines_resolved_roles() -> None:
    # The engine role gets its control-plane tools, and goal roles are expanded.
    domain = Registry(DOMAIN_PORT).create("data-science")
    resolved = resolve_domain(domain)
    text = (ROOT / DEFAULT_OUT / "data-science" / POLICIES_FILE).read_text("utf-8")
    rules = [r["allow"] for r in yaml.safe_load(text)["mcpAuthorization"]["rules"] if "allow" in r]
    named = {rule.split('"')[1] for rule in rules}
    assert named == set(resolved.policy.roles) | {"catalog"}
    assert any(name.startswith("ds.modeling.") for name in named)
    engine = next(r for r in rules if '"ds.engine"' in r)
    assert '"ds-tools/cancel_jobs"' in engine and '"ds-tools/open_visit"' in engine


@pytest.mark.parametrize(
    ("domain", "risky"),
    [
        ("example", ["fetch/fetch"]),
        ("data-science", ["ds-tools/create_formula_column", "ds-tools/generate_submission"]),
    ],
)
def test_the_checked_in_hook_metadata_names_each_domains_risky_tools(
    domain: str, risky: list[str]
) -> None:
    """Plan 6.7: the pack's marks, through the engine's resolution and the
    compiler, reach the ``risky`` expression the gateway evaluates."""
    pack = Registry(DOMAIN_PORT).create(domain)
    assert sorted(str(t) for t in resolve_domain(pack).policy.risky) == risky
    text = (ROOT / DEFAULT_OUT / domain / GUARDRAILS_FILE).read_text("utf-8")
    metadata = yaml.safe_load(text)["metadata"]
    assert metadata["risky"] == f"({QUALIFIED_TOOL}) in {list_of(risky)}"
    assert metadata["tool"] == QUALIFIED_TOOL


def test_a_file_no_domain_produces_is_stale_and_removed(tmp_path: Path) -> None:
    assert _mrg("policy", "compile", "--out", str(tmp_path))[0] == 0
    orphan = tmp_path / "removed-domain" / POLICIES_FILE
    orphan.parent.mkdir()
    orphan.write_text("# a domain that is gone\n", "utf-8")
    code, out, _ = _mrg("policy", "compile", "--out", str(tmp_path), "--check")
    assert code == 1 and "no installed domain produces it" in out and orphan.exists()
    # Compiling one domain leaves other files alone.
    assert _mrg("policy", "compile", "--out", str(tmp_path), "--domain", "example")[0] == 0
    assert orphan.exists()
    assert _mrg("policy", "compile", "--out", str(tmp_path))[0] == 0
    assert not orphan.exists()
    assert _mrg("policy", "compile", "--out", str(tmp_path), "--check")[0] == 0


def test_other_files_under_out_are_left_alone(tmp_path: Path) -> None:
    keep = [tmp_path / "notes.txt", tmp_path / "example" / "README.md"]
    (tmp_path / "example").mkdir()
    for path in keep:
        path.write_text("mine\n", "utf-8")
    assert _mrg("policy", "compile", "--out", str(tmp_path))[0] == 0
    assert all(path.read_text("utf-8") == "mine\n" for path in keep)


def test_the_run_binding_names_the_endpoints_the_launcher_registers() -> None:
    # The compiled binding requires this exact path; a launcher that registered
    # another would have every token refused (403) once 2.3 deploys the policy.
    for run_id in ("run-a", "r.1_x-y"):
        assert run_endpoint_path(run_id) == RUN_ENDPOINT_PREFIX + run_id + RUN_ENDPOINT_SUFFIX
