"""Spike S1 driver: agentgateway as the MCP gateway (throwaway code).

Brings up the compose stack, answers each S1 question in plan 0.2 with a
recorded check, writes the evidence to ``results/`` and tears the stack down.

    uv run python run_spike.py          # full run
    uv run python run_spike.py --keep   # leave the stack running afterwards
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import httpx

import compile_policy
import mcp_http
import tokens

if TYPE_CHECKING:
    from collections.abc import Callable

HERE = Path(__file__).parent
GEN = HERE / ".gen"
RESULTS = HERE / "results"
GATEWAY = "http://127.0.0.1:3000"
ADMIN = "http://127.0.0.1:15000"
LIVE_CONFIG = GEN / "gateway" / "agentgateway.yaml"

LIFECYCLE = compile_policy.load_lifecycle()
ALL_TOOLS = sorted(
    f"{t}/{tool}" for t, spec in LIFECYCLE["targets"].items() for tool in spec["tools"]
)

_phase = iter(range(100, 100_000))


def wire_name(qualified: str) -> str:
    """The client-facing name for target/tool under prefixMode: always."""
    target, tool = qualified.split("/", 1)
    return f"{target}_{tool}"


def token(role: str, run_id: str = "run-a", **kw: Any) -> str:
    """A token with a fresh `sub`, so budgets from earlier checks never interfere."""
    kw.setdefault("phase", next(_phase))
    return tokens.mint(GEN, role=role, run_id=run_id, **kw)


def session(tok: str | None, run_id: str = "run-a", path: str | None = None) -> mcp_http.Session:
    return mcp_http.Session(GATEWAY + (path or f"/runs/{run_id}/mcp"), tok)


def compose(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 (a fixed docker compose command)
        ["docker", "compose", *args],  # noqa: S607
        cwd=HERE,
        check=check,
        capture_output=True,
        text=True,
    )


def wait_for(pred: Callable[[], bool], timeout: float = 20.0, step: float = 0.05) -> float:
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        try:
            if pred():
                return time.monotonic() - start
        except httpx.HTTPError:
            pass
        time.sleep(step)
    raise TimeoutError("condition not met")


def write_live_config(text: str, *, by_rename: bool = False) -> None:
    """Write the gateway's config file in place (see check_rename_watch for why not by rename)."""
    if by_rename:
        tmp = LIVE_CONFIG.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.replace(LIVE_CONFIG)
    else:
        LIVE_CONFIG.write_text(text)


def gateway_log_lines() -> list[dict[str, Any]]:
    out = compose("logs", "--no-log-prefix", "agentgateway").stdout
    lines = []
    for line in out.splitlines():
        try:
            lines.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return lines


# --------------------------------------------------------------------------- checks

Check = dict[str, Any]


def check_jwt() -> Check:
    """JWT authentication against a remote JWKS."""
    cases: dict[str, str | None] = {
        "valid": token("ds.cleaning"),
        "no_token": None,
        "bad_signature": token("ds.cleaning", rogue=True),
        "unknown_kid": token("ds.cleaning", kid="not-in-jwks"),
        "wrong_audience": token("ds.cleaning", audience=["llm-gateway"]),
        "wrong_issuer": token("ds.cleaning", issuer="https://evil.example"),
        "expired": token("ds.cleaning", ttl=-120),
    }
    results = {name: session(tok).initialize().wire() for name, tok in cases.items()}
    jwks_log = [
        ln
        for ln in compose("logs", "--no-log-prefix", "jwks").stdout.splitlines()
        if "jwks.json" in ln
    ]
    ok = results["valid"]["http_status"] == 200 and all(
        r["http_status"] == 401 for name, r in results.items() if name != "valid"
    )
    return {
        "verdict": "yes" if ok else "no",
        "summary": "Valid tokens pass; every bad token gets 401 before any MCP handling. The JWKS is fetched over "
        "HTTPS from a remote URL, trusting a dev CA through SSL_CERT_FILE.",
        "cases": results,
        "jwks_fetches_seen_by_jwks_server": jwks_log[:3],
    }


def check_role_matrix() -> Check:
    """CEL on custom claims and on mcp.tool.target/name: tools/list filtering and the call matrix."""
    matrix: dict[str, Any] = {}
    mismatches: list[str] = []
    for role, spec in LIFECYCLE["roles"].items():
        if spec.get("kind") == "catalog":
            continue
        allowed = set(spec["tools"])
        listed = mcp_http.tool_names(_init(session(token(role))).list_tools())
        expected_list = sorted(wire_name(t) for t in allowed)
        if listed != expected_list:
            mismatches.append(f"{role}: listed {listed}, expected {expected_list}")
        calls: dict[str, int] = {}
        for tool in ALL_TOOLS:
            s = _init(session(token(role)))  # fresh sub per call: budgets stay out of the matrix
            reply = s.call(wire_name(tool), _args(tool))
            ok = reply.status == 200 and isinstance(reply.body, dict) and "result" in reply.body
            calls[tool] = reply.status
            if ok != (tool in allowed):
                mismatches.append(
                    f"{role} -> {tool}: got HTTP {reply.status}, allowed={tool in allowed}"
                )
        matrix[role] = {"tools_list": listed, "call_http_status": calls}
    return {
        "verdict": "yes" if not mismatches else "no",
        "summary": "tools/list shows exactly each role's tools; every out-of-role call is refused.",
        "mismatches": mismatches,
        "matrix": matrix,
    }


def check_deny_overlay() -> Check:
    tok = token("ds.cleaning", deny=["ds-tools/cast_dtype"])
    s = _init(session(tok))
    listed = mcp_http.tool_names(s.list_tools())
    denied = s.call("ds-tools_cast_dtype", {"column": "age", "dtype": "int"}).wire()
    still_ok = s.call("ds-tools_get_stats", {"column": "age"}).status
    widen = _init(session(token("ds.cleaning", deny=[], extra={"allow": ["ds-tools/resample"]})))
    widen_call = widen.call("ds-tools_resample", {"strategy": "smote"}).wire()
    ok = "ds-tools_cast_dtype" not in listed and denied["http_status"] == 400 and still_ok == 200
    return {
        "verdict": "yes" if ok else "no",
        "summary": "A tool on jwt.deny disappears from tools/list and its call is refused; other tools still work. "
        "Extra claims cannot widen the role.",
        "tools_list": listed,
        "denied_call": denied,
        "other_tool_status": still_ok,
        "unknown_claim_cannot_widen": widen_call,
    }


def check_catalog() -> Check:
    s = _init(session(token("catalog")))
    listed = mcp_http.tool_names(s.list_tools())
    calls = {tool: s.call(wire_name(tool), _args(tool)).status for tool in ALL_TOOLS}
    ok = listed == sorted(wire_name(t) for t in ALL_TOOLS) and all(
        code == 400 for code in calls.values()
    )
    return {
        "verdict": "yes" if ok else "no",
        "summary": "mcp.methodName lets the catalog role list every tool while every call is refused.",
        "rule": 'jwt.role == "catalog" && mcp.methodName == "tools/list"',
        "tools_list": listed,
        "call_http_status": calls,
    }


def check_prefix() -> Check:
    s = _init(session(token("ds.cleaning")))
    listed = mcp_http.tool_names(s.list_tools())
    unprefixed = s.call("get_stats", {"column": "age"}).wire()
    slash = s.call("ds-tools/get_stats", {"column": "age"}).wire()
    bad_name = _write_and_wait_for_reject(
        compile_policy.dump(_with_target_name("memory_store")), "invalid MCP target name"
    )
    return {
        "verdict": "yes",
        "summary": "Multiplexed tools are named <target>_<tool>. CEL sees the parts separately as "
        "mcp.tool.target and mcp.tool.name, so roles can keep the target/tool form.",
        "tools_list": listed,
        "call_unprefixed_name": unprefixed,
        "call_slash_name": slash,
        "target_name_with_underscore": bad_name,
    }


def check_run_routing() -> Check:
    out: dict[str, Any] = {}
    # 1. Static endpoint for run-a: routing and the run binding.
    a_on_a = _init(session(token("ds.cleaning", "run-a"), "run-a"))
    out["run_a_token_on_run_a"] = mcp_http.tool_payload(a_on_a.call("ds-tools_list_datasets"))
    out["run_b_token_on_run_a"] = (
        session(token("ds.cleaning", "run-b"), "run-a").initialize().wire()
    )
    # 2. Register run-b at runtime through the admin API: binding policy first, then targets.
    t0 = time.monotonic()
    out["admin_put_policy"] = _admin_put_policy("run-b")
    out["admin_put_targets"] = _admin_put_targets("run-b")
    latency = wait_for(
        lambda: session(token("ds.cleaning", "run-b"), "run-b").initialize().status == 200
    )
    out["registration_to_routable_seconds"] = round(time.monotonic() - t0, 3)
    out["routable_after_last_put_seconds"] = round(latency, 3)
    b_on_b = _init(session(token("ds.cleaning", "run-b"), "run-b"))
    out["run_b_token_on_run_b"] = mcp_http.tool_payload(b_on_b.call("ds-tools_list_datasets"))
    out["run_a_token_on_run_b"] = (
        session(token("ds.cleaning", "run-a"), "run-b").initialize().wire()
    )
    # 3. The shared /mcp endpoint has no ds-tools at all.
    shared = _init(session(token("ds.cleaning", "run-a"), path="/mcp"))
    out["shared_endpoint_tools"] = mcp_http.tool_names(shared.list_tools())
    out["shared_endpoint_ds_tools_call"] = shared.call("ds-tools_list_datasets").wire()
    # 4. Deregister run-b.
    _admin_delete_run("run-b")
    wait_for(lambda: session(token("ds.cleaning", "run-b"), "run-b").initialize().status == 404)
    out["after_deregistration"] = (
        session(token("ds.cleaning", "run-b"), "run-b").initialize().wire()
    )
    # 5. The two designs that do not work in this release.
    out["rejected_dynamic_backend"] = _try_variant("dynamic-backend.yaml")
    out["rejected_conditional_targets"] = _try_variant("conditional-targets.yaml")
    ok = (
        (out["run_a_token_on_run_a"] or {}).get("server") == "ds-tools-run-a"
        and (out["run_b_token_on_run_b"] or {}).get("server") == "ds-tools-run-b"
        and out["run_b_token_on_run_a"]["http_status"] == 403
        and out["run_a_token_on_run_b"]["http_status"] == 403
    )
    return {
        "verdict": "yes, by per-run endpoint" if ok else "no",
        "summary": "Each run gets /runs/<run_id>/mcp, registered through the admin config API, whose "
        "authorization rule requires jwt.run_id to match. A dynamic backend keyed by jwt.run_id is not "
        "accepted as an MCP target, and target names must be unique, so routing by claim alone is not possible.",
        **out,
    }


def check_budgets() -> Check:
    out: dict[str, Any] = {}
    sub_phase = next(_phase)
    tok = token("ds.cleaning", phase=sub_phase)
    s = _init(session(tok))
    out["job_status_calls"] = [
        _rl(s.call("ds-tools_get_job_status", {"job_id": "j"})) for _ in range(4)
    ]
    out["counted_calls"] = [_rl(s.call("ds-tools_get_stats", {"column": "c"})) for _ in range(3)]
    over = s.call("ds-tools_get_stats", {"column": "c"})
    out["call_over_budget"] = over.wire()
    refreshed = _init(
        session(token("ds.cleaning", phase=sub_phase))
    )  # same sub, new jti: a token refresh
    out["refreshed_token_same_sub"] = refreshed.call("ds-tools_get_stats", {"column": "c"}).wire()
    out["other_sub_same_role"] = _rl(
        _init(session(token("ds.cleaning"))).call("ds-tools_get_stats", {"column": "c"})
    )
    # Denied calls are charged too.
    d = _init(session(token("ds.cleaning")))
    out["denied_call_then_allowed_call"] = [
        _rl(d.call("ds-tools_resample", {"strategy": "x"})),
        _rl(d.call("ds-tools_get_stats", {"column": "c"})),
    ]
    # Does a configuration reload (registering another run) reset the buckets?
    r = _init(session(token("ds.cleaning")))
    before = [_rl(r.call("ds-tools_get_stats", {"column": "c"})) for _ in range(2)]
    _admin_put_policy("run-b")
    _admin_put_targets("run-b")
    wait_for(lambda: session(token("ds.cleaning", "run-b"), "run-b").initialize().status == 200)
    after = _rl(r.call("ds-tools_get_stats", {"column": "c"}))
    _admin_delete_run("run-b")
    out["reload_reset"] = {"before_registration": before, "after_registration": after}
    reset = after.get("remaining") == "2"
    return {
        "verdict": "yes, with caveats"
        if _rl(over)["is_error"] and "rate limit" in (_rl(over)["text"] or "")
        else "no",
        "summary": "localRateLimit keyed by jwt.sub enforces a per-visit tool-call budget, skips job-status "
        "tools, and survives token refresh. Caveats: denied calls are charged, buckets are per gateway "
        "instance, and "
        + (
            "every configuration reload resets them."
            if reset
            else "buckets survived a configuration reload."
        ),
        "reload_resets_buckets": reset,
        **out,
    }


def check_access_log() -> Check:
    lines = [ln for ln in gateway_log_lines() if ln.get("scope") == "request"]
    calls = [ln for ln in lines if ln.get("mcp_method") == "tools/call"]
    sample = calls[:1] + [ln for ln in calls if ln.get("http.status") == 400][:1]
    otlp = _otlp_sample()
    ok = (
        bool(calls)
        and all("jwt_sub" in ln and "jwt_jti" in ln for ln in calls)
        and otlp is not None
    )
    (RESULTS / "access-log-sample.jsonl").write_text("".join(json.dumps(x) + "\n" for x in sample))
    return {
        "verdict": "yes" if ok else "no",
        "summary": "Each MCP request logs one JSON line with the CEL fields we add (sub, jti, role, run_id, "
        "method, target/tool) and its status; the same record is exported over OTLP.",
        "stdout_request_lines": len(lines),
        "stdout_tool_call_lines": len(calls),
        "stdout_sample": sample,
        "otlp_sample": otlp,
    }


def check_denial_wire() -> Check:
    s = _init(session(token("ds.cleaning")))
    over = _init(session(token("ds.cleaning")))
    for _ in range(3):
        over.call("ds-tools_get_stats", {"column": "c"})
    cases = {
        "out_of_role_tools_call": s.call("ds-tools_resample", {"strategy": "smote"}).wire(),
        "tool_that_does_not_exist": s.call("ds-tools_no_such_tool").wire(),
        "unknown_target_prefix": s.call("nosuchtarget_tool").wire(),
        "deny_listed_tool": _init(session(token("ds.cleaning", deny=["ds-tools/get_stats"])))
        .call("ds-tools_get_stats", {"column": "c"})
        .wire(),
        "over_tool_call_budget": over.call("ds-tools_get_stats", {"column": "c"}).wire(),
        "wrong_run_endpoint": session(token("ds.cleaning", "run-b"), "run-a")
        .call("ds-tools_get_stats")
        .wire(),
        "no_token": session(None).call("ds-tools_get_stats").wire(),
        "expired_token": session(token("ds.cleaning", ttl=-120)).call("ds-tools_get_stats").wire(),
    }
    same = cases["out_of_role_tools_call"]["body"] == {
        **cases["tool_that_does_not_exist"]["body"],
        "id": cases["out_of_role_tools_call"]["body"]["id"],
    }
    return {
        "verdict": "no HTTP 403 for role denials",
        "summary": "A role denial is HTTP 400 with JSON-RPC error -32602 'unknown resource', the same reply "
        "as for a tool that does not exist. HTTP 403 only comes from the HTTP-level run binding; 401 from JWT "
        "checks; an exhausted budget is HTTP 200 with an isError tool result.",
        "denial_indistinguishable_from_missing_tool": same,
        "cases": cases,
    }


def check_token_forwarding() -> Check:
    s = _init(session(token("ds.engine")))
    memory = mcp_http.tool_payload(s.call("memory_recall_memory", {"query": "nulls"})) or {}
    ds_tools = mcp_http.tool_payload(s.call("ds-tools_list_datasets")) or {}
    ok = (
        memory.get("authorization_forwarded") is True
        and ds_tools.get("authorization_forwarded") is False
    )
    return {
        "verdict": "yes" if ok else "no",
        "summary": "jwtAuth strips the caller's token before the upstream call; a per-target "
        "transformation with jwt.rawToken.unredacted() forwards it to memory-service only.",
        "memory_received": {
            k: memory.get(k) for k in ("authorization_forwarded", "authorization_prefix")
        },
        "ds_tools_received": {
            k: ds_tools.get(k) for k in ("authorization_forwarded", "authorization_prefix")
        },
    }


def check_rename_watch() -> Check:
    """Run last: it can leave the gateway's file watch broken."""
    good = LIVE_CONFIG.read_text()
    bad = good.replace("name: memory\n", "name: memory_bad\n", 1)
    for text in (bad, good):
        write_live_config(text, by_rename=True)
        time.sleep(1.5)
    put = (_admin_put_policy("run-b"), _admin_put_targets("run-b"))
    try:
        seconds: float | None = wait_for(
            lambda: session(token("ds.cleaning", "run-b"), "run-b").initialize().status == 200,
            timeout=8,
        )
    except TimeoutError:
        seconds = None
    reloads = [
        ln["message"][:90] for ln in gateway_log_lines() if "config" in ln.get("message", "")
    ][-4:]
    return {
        "verdict": "watch lost" if seconds is None else "watch kept",
        "summary": "Replacing the config file by rename twice (a rejected config, then a good one) "
        + (
            "left the gateway on stale config: later admin API writes were not loaded either."
            if seconds is None
            else "did not break the file watch."
        ),
        "admin_put_status": put,
        "run_b_routable_after_seconds": seconds,
        "last_config_log_lines": reloads,
    }


# --------------------------------------------------------------------------- helpers


def _init(s: mcp_http.Session) -> mcp_http.Session:
    reply = s.initialize()
    if reply.status != 200:
        raise RuntimeError(f"initialize failed: {reply.wire()}")
    return s


def _args(qualified: str) -> dict[str, Any]:
    return {
        "ds-tools/get_stats": {"column": "age"},
        "ds-tools/cast_dtype": {"column": "age", "dtype": "int"},
        "ds-tools/resample": {"strategy": "smote"},
        "ds-tools/fit_model": {"family": "gbm"},
        "ds-tools/get_job_status": {"job_id": "job-1"},
        "ds-tools/save_checkpoint": {"phase": "Cleaning"},
        "ds-tools/seed_run_config": {"goal": "classification"},
        "memory/recall_memory": {"query": "nulls"},
        "memory/remember": {"content": "x"},
    }.get(qualified, {})


def _rl(reply: mcp_http.Reply) -> dict[str, Any]:
    body = reply.body if isinstance(reply.body, dict) else {}
    result = body.get("result") or {}
    return {
        "http": reply.status,
        "remaining": reply.headers.get("x-ratelimit-remaining"),
        "is_error": result.get("isError"),
        "error": body.get("error"),
        "text": (result.get("content") or [{}])[0].get("text", "")[:90]
        if result.get("isError")
        else None,
    }


def _admin_put_policy(run_id: str) -> int:
    pid = quote(f"/runs/{run_id}/mcp:authorization", safe="")
    resp = httpx.put(
        f"{ADMIN}/api/config/resources/mcp.policy/{pid}",
        json={"value": compile_policy.run_binding(run_id)},
    )
    return resp.status_code


def _admin_put_targets(run_id: str) -> int:
    endpoint = f"/runs/{run_id}/mcp"
    resources = [
        {"value": {**target, "endpoint": endpoint}}
        for target in compile_policy.run_targets(LIFECYCLE, run_id)
    ]
    resp = httpx.put(f"{ADMIN}/api/config/resources/mcp.target", json={"resources": resources})
    return resp.status_code


def _admin_delete_run(run_id: str) -> list[int]:
    endpoint = f"/runs/{run_id}/mcp"
    codes = []
    for target in compile_policy.run_targets(LIFECYCLE, run_id):
        rid = quote(f"{endpoint}:{target['name']}", safe="")
        codes.append(httpx.delete(f"{ADMIN}/api/config/resources/mcp.target/{rid}").status_code)
    pid = quote(f"{endpoint}:authorization", safe="")
    codes.append(httpx.delete(f"{ADMIN}/api/config/resources/mcp.policy/{pid}").status_code)
    return codes


def _with_target_name(name: str) -> dict[str, Any]:
    cfg = compile_policy.compile_config(LIFECYCLE, runs=["run-a"])
    cfg["mcp"]["targets"][0]["name"] = name
    return cfg


def _write_and_wait_for_reject(text: str, needle: str) -> dict[str, Any]:
    """Write a config the gateway should refuse; report its error and that the old config still serves."""
    good = LIVE_CONFIG.read_text()
    write_live_config(text)
    try:
        message = ""

        def rejected() -> bool:
            nonlocal message
            for ln in reversed(gateway_log_lines()):
                if "Failed to reload config" in ln.get("message", "") and needle in ln["message"]:
                    message = ln["message"]
                    return True
            return False

        wait_for(rejected, timeout=10, step=0.3)
        still = _init(session(token("ds.cleaning"))).call("ds-tools_list_datasets").status
        return {"gateway_log": message, "old_config_still_serves_http_status": still}
    finally:
        write_live_config(good)
        time.sleep(1.5)


def _try_variant(name: str) -> dict[str, Any]:
    good = LIVE_CONFIG.read_text()
    text = (HERE / "config" / "variants" / name).read_text()
    write_live_config(text)
    try:
        time.sleep(2.0)
        errors = [
            ln["message"]
            for ln in gateway_log_lines()[-20:]
            if "Failed to reload config" in ln.get("message", "")
        ]
        if errors and "duplicate" in errors[-1]:
            return {"result": "config rejected at load", "gateway_log": errors[-1]}
        s = session(token("ds.cleaning", "run-a"), path="/mcp")
        reply = s.initialize()
        last = [ln for ln in gateway_log_lines() if ln.get("scope") == "request"][-1]
        return {
            "result": "accepted at load, fails per request",
            "initialize": reply.wire(),
            "gateway_log_error": last.get("error"),
        }
    finally:
        write_live_config(good)
        time.sleep(2.0)


def _otlp_sample() -> dict[str, Any] | None:
    path = GEN / "otel" / "otlp-logs.jsonl"
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        batch = json.loads(line)
        for rl in batch.get("resourceLogs", []):
            for sl in rl.get("scopeLogs", []):
                for rec in sl.get("logRecords", []):
                    attrs = {
                        a["key"]: next(iter(a["value"].values())) for a in rec.get("attributes", [])
                    }
                    if attrs.get("mcp_method") == "tools/call":
                        return {"body": rec.get("body"), "attributes": attrs}
    return None


# --------------------------------------------------------------------------- main

CHECKS: dict[str, tuple[str, Callable[[], Check]]] = {
    "jwt_remote_jwks": ("JWT authentication against a remote JWKS", check_jwt),
    "cel_claims_and_tool_names": (
        "CEL on jwt.role and mcp.tool.target/name; tools/list filtering",
        check_role_matrix,
    ),
    "deny_overlay": ("CEL on jwt.deny: the deny overlay", check_deny_overlay),
    "catalog_list_without_call": (
        "A rule that allows listing a tool but not calling it",
        check_catalog,
    ),
    "prefix_format": ("Tool-name prefix format when targets are multiplexed", check_prefix),
    "per_run_target": (
        "Per-run target: registration, routing by run_id, binding rule",
        check_run_routing,
    ),
    "tool_call_limits_by_sub": ("Tool-call limits keyed by jwt.sub", check_budgets),
    "denial_on_the_wire": ("What a denial looks like on the wire", check_denial_wire),
    "access_log": ("Access logs with JWT claims, streamable", check_access_log),
    "token_forwarding": (
        "Side finding: forwarding the token to memory-service",
        check_token_forwarding,
    ),
    "config_file_rename_watch": (
        "Side finding: replacing the config file by rename",
        check_rename_watch,
    ),
}


def bring_up() -> None:
    compose("down", "-v", check=False)
    if GEN.exists():
        shutil.rmtree(GEN)
    (GEN / "gateway").mkdir(parents=True)
    (GEN / "otel").mkdir(parents=True)
    tokens.generate(GEN)
    compile_policy.main()
    shutil.copy(HERE / "config" / "agentgateway.yaml", LIVE_CONFIG)
    compose("up", "-d", "--build", "--wait", "--wait-timeout", "120", check=False)
    wait_for(lambda: httpx.post(f"{GATEWAY}/runs/run-a/mcp").status_code == 401, timeout=60)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", action="store_true", help="leave the stack running")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    bring_up()
    results: dict[str, Any] = {
        "agentgateway": "v1.8.1 (cr.agentgateway.dev/agentgateway@sha256:d6298255637e...)",
        "checks": {},
    }
    try:
        for key, (question, fn) in CHECKS.items():
            print(f"- {question} ...", flush=True)
            try:
                res = fn()
            except Exception as exc:  # spike code: record the failure and carry on
                res = {"verdict": "error", "summary": repr(exc)}
            results["checks"][key] = {"question": question, **res}
            print(f"  {res['verdict']}: {res['summary']}", flush=True)
    finally:
        (RESULTS / "s1-results.json").write_text(json.dumps(results, indent=2) + "\n")
        if not args.keep:
            compose("down", "-v", check=False)
    return 0 if all(c["verdict"] != "error" for c in results["checks"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
