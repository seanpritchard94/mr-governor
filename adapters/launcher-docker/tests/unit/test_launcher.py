"""``DockerLauncher`` on its real HTTP path, against the fakes of the Docker and gateway APIs."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from governor_core.ports.launcher import (
    ImageRef,
    LaunchedTarget,
    LaunchError,
    LaunchRequest,
    ProbeTokens,
)
from governor_core.registry import AdapterOptionsError
from governor_core.types.json import JsonObject
from governor_launcher_docker import DockerLauncher, container_name, network_alias
from governor_launcher_docker.fakes import (
    GATEWAY_CONTAINER,
    FakeAgentgateway,
    FakeDocker,
    FakeNetwork,
    FakeTime,
    build_launcher,
)
from governor_launcher_docker.launcher import (
    ENV_LAUNCH_OPTIONS,
    ENV_RUN_ID,
    ENV_RUN_STORE_ROOT,
    LABEL_LAUNCH,
    LABEL_RUN_ID,
)
from governor_launcher_docker.loader import load

REPO = "mr-governor/ds-tools"
IMAGE_ID = "sha256:" + "1" * 64
REPO_DIGEST = "sha256:" + "2" * 64
OPTIONS: JsonObject = {"dataset": "/data/titanic", "train_file": "train.csv", "job_timeout": 600}


def request(
    run_id: str = "run-1",
    digest: str = IMAGE_ID,
    shared: frozenset[str] = frozenset({"fetch", "memory"}),
) -> LaunchRequest:
    return LaunchRequest(
        run_id=run_id,
        target="ds-tools",
        image=ImageRef(repository=REPO, digest=digest),
        options=OPTIONS,
        shared_targets=shared,
    )


class World:
    def __init__(self, tmp_path: Path, **overrides: Any) -> None:
        self.docker = FakeDocker()
        self.docker.add_image(REPO, IMAGE_ID, REPO_DIGEST)
        self.gateway = FakeAgentgateway()
        self.time = FakeTime()
        self.root = tmp_path / "runstore"
        self.launcher: DockerLauncher = build_launcher(
            self.docker,
            self.gateway,
            run_store_root=str(self.root),
            time=self.time,
            **overrides,
        )

    def launch(self, req: LaunchRequest | None = None) -> LaunchedTarget:
        return asyncio.run(self.launcher.launch(req or request()))


def env_of(spec: dict[str, Any]) -> dict[str, str]:
    return dict(item.split("=", 1) for item in spec["Env"])


def test_launch_starts_registers_and_returns_the_runs_gateway_endpoint(tmp_path: Path) -> None:
    world = World(tmp_path)
    launched = world.launch()

    assert str(launched.endpoint) == "https://agentgateway:8443/runs/run-1/mcp"
    assert launched.handle == container_name("ds-tools", "run-1") == "mrg-ds-tools-run-1"
    container = world.docker.by_name("mrg-ds-tools-run-1")
    assert container is not None and container.status == "running"
    # Pinned by content: the local image id, never a tag.
    assert container.spec["Image"] == IMAGE_ID
    assert container.spec["Labels"][LABEL_RUN_ID] == "run-1"
    assert container.spec["HostConfig"]["NetworkMode"] == "mrg-ds-tools-run-1"
    alias = network_alias("ds-tools", "run-1")
    assert alias.startswith("ds-tools-run-1-")
    endpoints = container.spec["NetworkingConfig"]["EndpointsConfig"]
    assert endpoints == {"mrg-ds-tools-run-1": {"Aliases": [alias]}}
    env = env_of(container.spec)
    assert env[ENV_RUN_ID] == "run-1"
    assert json.loads(env[ENV_LAUNCH_OPTIONS]) == OPTIONS
    assert env[ENV_RUN_STORE_ROOT] == "/runstore"
    assert env["MRG_MCP_TLS_CERT_FILE"] == "/certs/tls.crt"
    target = world.gateway.targets["/runs/run-1/mcp:ds-tools"]
    assert target["mcp"] == {"host": f"https://{alias}:8443/mcp"}
    # It waited for the health check, then for the gateway's reload.
    assert world.time.slept


def test_the_run_store_mounts_isolate_runs(tmp_path: Path) -> None:
    world = World(tmp_path)
    world.launch()
    container = world.docker.by_name("mrg-ds-tools-run-1")
    assert container is not None
    mounts = {m["Target"]: m for m in container.spec["HostConfig"]["Mounts"]}
    assert mounts["/data"]["ReadOnly"] is True
    for tree in ("results", "checkpoints"):
        shared = mounts[f"/runstore/{tree}"]
        own = mounts[f"/runstore/{tree}/run-1"]
        assert shared["ReadOnly"] is True and shared["VolumeOptions"] == {"Subpath": tree}
        assert own["ReadOnly"] is False and own["VolumeOptions"] == {"Subpath": f"{tree}/run-1"}
        # The launcher made the run's own directory, so the subpath exists.
        assert (world.root / tree / "run-1").is_dir()
    assert not any("runs" in m.get("VolumeOptions", {}).get("Subpath", "") for m in mounts.values())
    assert "/runstore/runs" not in mounts


def test_an_image_is_found_by_its_repo_digest_and_started_by_id(tmp_path: Path) -> None:
    world = World(tmp_path)
    world.launch(request(digest=REPO_DIGEST))
    container = world.docker.by_name("mrg-ds-tools-run-1")
    assert container is not None and container.spec["Image"] == IMAGE_ID


@pytest.mark.parametrize(
    "image",
    [
        ImageRef(repository=REPO, digest="sha256:" + "9" * 64),
        ImageRef(repository="someone/else", digest=IMAGE_ID),
    ],
    ids=["unknown digest", "another repository"],
)
def test_an_image_the_daemon_does_not_hold_is_refused_without_a_pull(
    tmp_path: Path, image: ImageRef
) -> None:
    world = World(tmp_path)
    req = request().model_copy(update={"image": image})
    with pytest.raises(LaunchError, match="never pulls"):
        world.launch(req)
    assert world.docker.containers == {}
    assert not any("pull" in path or "create" in path for _, path in world.docker.requests)


@pytest.mark.parametrize(
    ("outcome", "message"),
    [
        ("unhealthy", "unhealthy"),
        ("exited", "stopped while starting"),
        ("none", "no HEALTHCHECK"),
    ],
)
def test_a_container_that_never_turns_healthy_is_removed(
    tmp_path: Path, outcome: str, message: str
) -> None:
    world = World(tmp_path)
    world.docker.outcome = outcome
    with pytest.raises(LaunchError, match=message):
        world.launch()
    assert world.docker.containers == {}
    assert world.docker.removed == ["mrg-ds-tools-run-1"]
    assert world.gateway.targets == {}


def test_the_health_wait_times_out(tmp_path: Path) -> None:
    world = World(tmp_path, health_timeout_seconds=3, poll_interval_seconds=1)
    world.docker.healthy_after = 1000
    with pytest.raises(LaunchError, match="not healthy after 3s"):
        world.launch()
    assert world.docker.containers == {}


def test_a_registration_the_gateway_refuses_removes_the_container(tmp_path: Path) -> None:
    world = World(tmp_path)
    world.gateway.refuse_puts = True
    with pytest.raises(LaunchError, match="refused"):
        world.launch()
    assert world.docker.containers == {}


def test_an_endpoint_that_never_becomes_routable_fails_the_launch(tmp_path: Path) -> None:
    world = World(
        tmp_path,
        gateway={
            "admin_url": "http://agentgateway:15000",
            "mcp_url": "https://agentgateway:8443",
            "ready_timeout_seconds": 2,
        },
    )
    world.gateway.routable_after = 10_000
    with pytest.raises(LaunchError, match="not routable after 2s"):
        world.launch()
    assert world.docker.containers == {}
    assert world.gateway.targets == {}, "the target was deregistered again"


def test_a_name_in_use_is_not_removed(tmp_path: Path) -> None:
    world = World(tmp_path)
    world.launch()
    with pytest.raises(LaunchError, match="already exists"):
        world.launch()
    assert world.docker.by_name("mrg-ds-tools-run-1") is not None
    assert "mrg-ds-tools-run-1" in world.docker.networks
    assert world.docker.removed == world.docker.removed_networks == []


def test_remove_deregisters_first_then_removes_and_is_idempotent(tmp_path: Path) -> None:
    world = World(tmp_path)
    launched = world.launch()
    asyncio.run(world.launcher.remove(launched))
    asyncio.run(world.launcher.remove(launched))
    assert world.gateway.targets == {}
    assert world.gateway.deleted == ["/runs/run-1/mcp:ds-tools"] * 2
    assert world.docker.removed == ["mrg-ds-tools-run-1"]
    assert world.docker.networks == {}
    assert world.docker.removed_networks == ["mrg-ds-tools-run-1"]
    stop = ("POST", "/containers/mrg-ds-tools-run-1/stop")
    assert stop in world.docker.requests


def test_concurrent_runs_get_their_own_containers_and_endpoints(tmp_path: Path) -> None:
    world = World(tmp_path)

    async def both() -> tuple[LaunchedTarget, LaunchedTarget]:
        return await asyncio.gather(
            world.launcher.launch(request("run-a")), world.launcher.launch(request("run-b"))
        )

    a, b = asyncio.run(both())
    assert a.endpoint != b.endpoint and a.handle != b.handle
    for run_id in ("run-a", "run-b"):
        container = world.docker.by_name(f"mrg-ds-tools-{run_id}")
        assert container is not None
        own = [
            m["Target"] for m in container.spec["HostConfig"]["Mounts"] if m["ReadOnly"] is False
        ]
        assert own == [f"/runstore/results/{run_id}", f"/runstore/checkpoints/{run_id}"]


def test_the_launchers_own_variables_cannot_be_overridden(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="MRG_RUN_ID"):
        World(tmp_path, env={"MRG_RUN_ID": "other"})


def test_target_policies_are_copied_into_the_registration(tmp_path: Path) -> None:
    policies = {"backendTLS": {"root": "/certs/ca.pem"}}
    world = World(
        tmp_path,
        gateway={
            "admin_url": "http://agentgateway:15000",
            "mcp_url": "https://agentgateway:8443",
            "target_policies": policies,
        },
    )
    world.launch()
    assert world.gateway.targets["/runs/run-1/mcp:ds-tools"]["policies"] == policies


def test_the_loader_validates_its_options(tmp_path: Path) -> None:
    with pytest.raises(AdapterOptionsError):
        load({"network": {"gateway_container": "gw"}})
    with pytest.raises(AdapterOptionsError):
        # A shared network by name (Phase 1's option) is refused: each launch gets its own.
        load(
            {
                "network": "mrg",
                "run_store": {"volume": "v", "local_root": str(tmp_path)},
                "gateway": {"admin_url": "http://a:1", "mcp_url": "https://a:2"},
            }
        )
    with pytest.raises(AdapterOptionsError):
        load(
            {
                "network": {"gateway_container": "gw"},
                "run_store": {"volume": "v", "local_root": str(tmp_path)},
                "gateway": {"admin_url": "http://a:1", "mcp_url": "https://a:2"},
                # The alias is derived (network_alias), never configured.
                "host_template": "{target}-{run_id}",
            }
        )
    launcher = load(
        {
            "network": {"gateway_container": "gw"},
            "run_store": {"volume": "v", "local_root": str(tmp_path)},
            "gateway": {"admin_url": "http://a:1", "mcp_url": "https://a:2"},
        }
    )
    assert isinstance(launcher, DockerLauncher)
    asyncio.run(launcher.aclose())


def test_a_lost_create_reply_does_not_leave_the_container_behind(tmp_path: Path) -> None:
    world = World(tmp_path)
    world.docker.lose_create_reply = True
    with pytest.raises(LaunchError, match="could not create"):
        world.launch()
    assert world.docker.containers == {}
    assert world.docker.removed == ["mrg-ds-tools-run-1"]


def test_remove_still_removes_the_container_when_the_gateway_fails(tmp_path: Path) -> None:
    world = World(tmp_path)
    launched = world.launch()
    world.gateway.refuse_deletes = True
    with pytest.raises(LaunchError, match="could not remove"):
        asyncio.run(world.launcher.remove(launched))
    assert world.docker.removed == ["mrg-ds-tools-run-1"]


def test_a_failed_launch_removes_the_container_when_the_gateway_is_down(tmp_path: Path) -> None:
    world = World(tmp_path)
    world.gateway.refuse_puts = True
    world.gateway.refuse_deletes = True
    with pytest.raises(LaunchError, match="refused"):
        world.launch()
    assert world.docker.containers == {}
    assert world.docker.removed == ["mrg-ds-tools-run-1"]


def test_a_launch_cancelled_mid_create_does_not_leave_the_container_behind(
    tmp_path: Path,
) -> None:
    world = World(tmp_path)
    world.docker.cancel_create = True
    with pytest.raises(asyncio.CancelledError):
        world.launch()
    assert world.docker.containers == {}
    assert world.docker.removed == ["mrg-ds-tools-run-1"]


def test_a_cancelled_create_never_removes_another_launchs_container(tmp_path: Path) -> None:
    world = World(tmp_path)
    world.launch()
    # A container by that name with no network of its own (left by an older launcher),
    # so this launch makes its network and gets as far as the container's create.
    del world.docker.networks["mrg-ds-tools-run-1"]
    world.docker.cancel_create = True
    with pytest.raises(asyncio.CancelledError):
        world.launch()  # the daemon would answer 409: the name is the first launch's
    assert world.docker.by_name("mrg-ds-tools-run-1") is not None
    assert world.docker.removed == []
    assert world.gateway.deleted == []
    # Its own network went again.
    assert world.docker.networks == {}
    assert world.docker.removed_networks == ["mrg-ds-tools-run-1"]


# ----- network isolation (plan 2.5) ---------------------------------------------------


def test_each_launch_gets_an_internal_network_that_only_it_and_the_gateway_join(
    tmp_path: Path,
) -> None:
    world = World(tmp_path)

    async def both() -> None:
        await asyncio.gather(
            world.launcher.launch(request("run-a")), world.launcher.launch(request("run-b"))
        )

    asyncio.run(both())
    for run_id in ("run-a", "run-b"):
        name = f"mrg-ds-tools-{run_id}"
        network = world.docker.networks[name]
        container = world.docker.by_name(name)
        assert container is not None
        assert network.internal is True
        assert network.labels[LABEL_RUN_ID] == run_id
        assert network.labels[LABEL_LAUNCH] == container.spec["Labels"][LABEL_LAUNCH]
        assert sorted(network.attached.values()) == sorted([GATEWAY_CONTAINER, name])


def test_a_network_with_egress_can_be_chosen(tmp_path: Path) -> None:
    world = World(tmp_path, network={"gateway_container": "gw", "internal": False})
    world.launch()
    assert world.docker.networks["mrg-ds-tools-run-1"].internal is False


@pytest.mark.parametrize(
    "fail",
    ["unhealthy", "refuse_puts", "lose_create_reply", "refuse_connect"],
)
def test_a_failed_launch_removes_its_network(tmp_path: Path, fail: str) -> None:
    world = World(tmp_path)
    if fail == "unhealthy":
        world.docker.outcome = "unhealthy"
    elif fail == "refuse_puts":
        world.gateway.refuse_puts = True
    else:
        setattr(world.docker, fail, True)
    with pytest.raises(LaunchError):
        world.launch()
    assert world.docker.containers == {}
    assert world.docker.networks == {}
    assert world.docker.removed_networks == ["mrg-ds-tools-run-1"]


def test_a_lost_network_create_reply_does_not_leave_the_network_behind(tmp_path: Path) -> None:
    world = World(tmp_path)
    world.docker.lose_network_reply = True
    with pytest.raises(LaunchError, match="could not create network"):
        world.launch()
    assert world.docker.networks == {}
    assert world.docker.containers == {}


def test_remove_removes_the_network_when_the_gateway_fails(tmp_path: Path) -> None:
    world = World(tmp_path)
    launched = world.launch()
    world.gateway.refuse_deletes = True
    with pytest.raises(LaunchError, match="could not remove"):
        asyncio.run(world.launcher.remove(launched))
    assert world.docker.networks == {}


_DNS_LABEL = re.compile(r"^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$")
LONGEST_RUN_ID = "R" + "un.id_" * 21 + "x"  # 128 characters, the most the core accepts


def test_a_128_character_run_id_gets_a_dns_safe_alias_the_gateway_uses(tmp_path: Path) -> None:
    assert len(LONGEST_RUN_ID) == 128
    world = World(tmp_path)
    world.launch(request(run_id=LONGEST_RUN_ID))
    container = world.docker.by_name(container_name("ds-tools", LONGEST_RUN_ID))
    assert container is not None and container.status == "running"
    network = container_name("ds-tools", LONGEST_RUN_ID)
    (alias,) = container.spec["NetworkingConfig"]["EndpointsConfig"][network]["Aliases"]
    assert _DNS_LABEL.fullmatch(alias) and len(alias) <= 63
    assert alias.startswith("ds-tools-r")
    # The gateway is registered against exactly the alias the container answers to.
    target = world.gateway.targets[f"/runs/{LONGEST_RUN_ID}/mcp:ds-tools"]
    assert target["mcp"] == {"host": f"https://{alias}:8443/mcp"}
    # The run id itself is carried whole where the container needs it.
    assert env_of(container.spec)[ENV_RUN_ID] == LONGEST_RUN_ID
    assert container.spec["Labels"][LABEL_RUN_ID] == LONGEST_RUN_ID


@pytest.mark.parametrize(
    ("target", "run_id"),
    [("ds-tools", "run-1"), ("ds-tools", LONGEST_RUN_ID), ("a.b", "_"), ("...", "9")],
)
def test_every_alias_is_one_dns_label(target: str, run_id: str) -> None:
    alias = network_alias(target, run_id)
    assert _DNS_LABEL.fullmatch(alias), alias
    assert network_alias(target, run_id) == alias


@pytest.mark.parametrize(
    ("one", "other"),
    [
        (("ds-tools", "Run-A"), ("ds-tools", "run-a")),
        (("ds-tools", "a.b"), ("ds-tools", "a-b")),
        (("ds-tools", "a_b"), ("ds-tools", "a-b")),
        (("ds-tools", LONGEST_RUN_ID), ("ds-tools", LONGEST_RUN_ID[:-1] + "y")),
        (("ds-tools", "run-1"), ("notes", "run-1")),
        (("ds", "tools-run"), ("ds-tools", "run")),
    ],
)
def test_aliases_differ_per_run_and_target(one: tuple[str, str], other: tuple[str, str]) -> None:
    assert network_alias(*one) != network_alias(*other)


def test_a_network_an_earlier_launch_of_the_run_left_is_reclaimed(tmp_path: Path) -> None:
    world = World(tmp_path)
    launched = world.launch()
    # The engine stopped after the network was made: only the gateway is on it.
    asyncio.run(world.launcher.remove(launched))
    world.docker.networks["mrg-ds-tools-run-1"] = FakeNetwork(
        id="n-stale",
        name="mrg-ds-tools-run-1",
        internal=True,
        labels={LABEL_RUN_ID: "run-1", "dev.mr-governor.target": "ds-tools", LABEL_LAUNCH: "x"},
    )
    world.docker.networks["mrg-ds-tools-run-1"].attached[GATEWAY_CONTAINER] = GATEWAY_CONTAINER
    world.launch()
    network = world.docker.networks["mrg-ds-tools-run-1"]
    assert network.labels[LABEL_LAUNCH] != "x"


def test_another_runs_network_by_that_name_is_never_reclaimed(tmp_path: Path) -> None:
    world = World(tmp_path)
    world.docker.networks["mrg-ds-tools-run-1"] = FakeNetwork(
        id="n-stale",
        name="mrg-ds-tools-run-1",
        internal=True,
        labels={LABEL_RUN_ID: "other", "dev.mr-governor.target": "ds-tools", LABEL_LAUNCH: "x"},
    )
    with pytest.raises(LaunchError, match="already exists"):
        world.launch()
    assert world.docker.networks["mrg-ds-tools-run-1"].labels[LABEL_LAUNCH] == "x"


# ----- the two-token readiness probe (plan 2.3) ---------------------------------------

PROBE = ProbeTokens(own=SecretStr("own-token"), foreign=SecretStr("foreign-token"))


def probed(run_id: str = "run-1") -> LaunchRequest:
    return request(run_id).model_copy(update={"probe": PROBE})


def _token_world(tmp_path: Path, **overrides: Any) -> World:
    world = World(tmp_path, **overrides)
    world.gateway.tokens = {"own-token": "run-1", "foreign-token": "probe-elsewhere"}
    return world


def test_ready_means_the_runs_token_is_served_and_another_runs_is_refused(
    tmp_path: Path,
) -> None:
    world = _token_world(tmp_path)
    target = world.launch(probed())
    assert str(target.endpoint) == "https://agentgateway:8443/runs/run-1/mcp"
    sent = [t for t in world.gateway.authorizations if t is not None]
    assert sent[-1] == "foreign-token", "the foreign probe runs once the run's token is served"
    assert "own-token" in sent
    assert None not in world.gateway.authorizations, "every probe carries a token"


def test_a_gateway_that_serves_another_runs_token_fails_the_launch_at_once(
    tmp_path: Path,
) -> None:
    world = _token_world(tmp_path)
    world.gateway.enforce_binding = False
    world.gateway.routable_after = 0
    with pytest.raises(LaunchError, match="accepted another run's token"):
        world.launch(probed())
    assert world.docker.containers == {}
    assert world.gateway.targets == {}, "the target was deregistered again"
    assert 0.2 not in world.time.slept, "no gateway poll: the binding is missing, not late"


def test_without_probe_tokens_a_token_checking_gateway_never_reports_ready(
    tmp_path: Path,
) -> None:
    world = _token_world(
        tmp_path,
        gateway={
            "admin_url": "http://agentgateway:15000",
            "mcp_url": "https://agentgateway:8443",
            "ready_timeout_seconds": 2,
        },
    )
    with pytest.raises(LaunchError, match=r"not routable after 2s \(last probe: HTTP 401\)"):
        world.launch()
    assert world.docker.containers == {}


# ----- shared targets (plan 8.2, decision record 0019) ------------------------------

FETCH_POLICIES: JsonObject = {
    "backendTLS": {"root": "/certs/ca/ca.crt", "hostname": "fetch"},
    "backendAuth": {"key": {"value": {"file": "/secrets/fetch/key"}}},
}


def shared_world(tmp_path: Path, **gateway: Any) -> World:
    return World(
        tmp_path,
        gateway={
            "admin_url": "http://agentgateway:15000",
            "mcp_url": "https://agentgateway:8443",
            "target_policies": {"backendTLS": {"root": "/certs/ca/ca.crt"}},
            "shared_targets": [
                {"name": "fetch", "url": "https://fetch:8443/mcp", "policies": FETCH_POLICIES},
                {"name": "memory", "url": "https://memory-service:8443/mcp"},
            ],
            **gateway,
        },
    )


def test_shared_targets_join_each_runs_endpoint_with_their_own_policies(tmp_path: Path) -> None:
    world = shared_world(tmp_path)
    world.launch(request("run-a"))
    world.launch(request("run-b"))
    for run_id in ("run-a", "run-b"):
        fetch = world.gateway.targets[f"/runs/{run_id}/mcp:fetch"]
        assert fetch["mcp"] == {"host": "https://fetch:8443/mcp"}
        # Its own policies (the brokered key), not the launched servers' target_policies.
        assert fetch["policies"] == FETCH_POLICIES
        memory = world.gateway.targets[f"/runs/{run_id}/mcp:memory"]
        assert "policies" not in memory
        launched = world.gateway.targets[f"/runs/{run_id}/mcp:ds-tools"]
        assert launched["policies"] == {"backendTLS": {"root": "/certs/ca/ca.crt"}}


def test_only_the_shared_targets_the_run_names_join_its_endpoint(tmp_path: Path) -> None:
    # Leak 2 (decision record 0026): one deployment configures fetch for the
    # research domain, and a run whose domain names no shared target (data
    # science) must not get it on its endpoint.
    world = shared_world(tmp_path)
    world.launch(request("run-ds", shared=frozenset()))
    world.launch(request("run-fetch", shared=frozenset({"fetch", "not-configured"})))
    assert sorted(world.gateway.targets) == [
        "/runs/run-ds/mcp:ds-tools",
        "/runs/run-fetch/mcp:ds-tools",
        "/runs/run-fetch/mcp:fetch",
    ]


def test_ready_needs_the_launched_targets_tools_listed_not_only_initialize(
    tmp_path: Path,
) -> None:
    """Plan 4.4: the gateway fails open, so with shared targets on the endpoint
    initialize answers 200 while the launched target is unreachable. The probe
    waits until its tools are listed, and fails the launch if they never are."""
    world = shared_world(tmp_path, ready_timeout_seconds=2)
    world.gateway.unreachable = {"ds-tools"}
    with pytest.raises(LaunchError, match="no tool of ds-tools listed"):
        world.launch()
    assert world.gateway.targets == {}, "the targets were deregistered again"
    # Unreachable shared targets do not hold a launch back.
    world.gateway.unreachable = {"memory", "fetch"}
    world.launch()


def test_shared_targets_are_registered_in_the_same_admin_write(tmp_path: Path) -> None:
    world = shared_world(tmp_path)
    world.gateway.refuse_puts = True
    with pytest.raises(LaunchError):
        world.launch()
    # One refused write registered nothing: never a shared target without its run's server.
    assert world.gateway.targets == {}


def test_shared_targets_leave_with_the_runs_last_launched_target(tmp_path: Path) -> None:
    world = shared_world(tmp_path)
    a = world.launch(request("run-a"))
    world.launch(request("run-b"))
    asyncio.run(world.launcher.remove(a))
    assert sorted(world.gateway.targets) == [
        "/runs/run-b/mcp:ds-tools",
        "/runs/run-b/mcp:fetch",
        "/runs/run-b/mcp:memory",
    ]
    assert world.gateway.deleted == [
        "/runs/run-a/mcp:ds-tools",
        "/runs/run-a/mcp:fetch",
        "/runs/run-a/mcp:memory",
    ]
    # Removing again is not an error (the gateway answers 404).
    asyncio.run(world.launcher.remove(a))


def test_a_launched_target_may_not_take_a_shared_targets_name(tmp_path: Path) -> None:
    world = World(
        tmp_path,
        gateway={
            "admin_url": "http://agentgateway:15000",
            "mcp_url": "https://agentgateway:8443",
            "shared_targets": [{"name": "ds-tools", "url": "https://other:8443/mcp"}],
        },
    )
    with pytest.raises(LaunchError, match="shared target"):
        world.launch()
    assert world.gateway.targets == {}
    assert world.docker.by_name("mrg-ds-tools-run-1") is None


def test_shared_target_names_must_be_unique(tmp_path: Path) -> None:
    with pytest.raises(AdapterOptionsError, match="repeat"):
        load(
            {
                "network": {"gateway_container": "gw"},
                "run_store": {"volume": "v", "local_root": str(tmp_path)},
                "gateway": {
                    "admin_url": "http://a:1",
                    "mcp_url": "https://a:2",
                    "shared_targets": [
                        {"name": "fetch", "url": "https://fetch:8443/mcp"},
                        {"name": "fetch", "url": "https://fetch2:8443/mcp"},
                    ],
                },
            }
        )


def test_a_refused_delete_still_removes_the_runs_shared_targets(tmp_path: Path) -> None:
    world = shared_world(tmp_path)
    launched = world.launch()
    # The admin API refuses every delete: each name is still tried.
    world.gateway.refuse_deletes = True
    with pytest.raises(LaunchError):
        asyncio.run(world.launcher.remove(launched))
    assert world.gateway.deleted == [
        "/runs/run-1/mcp:ds-tools",
        "/runs/run-1/mcp:fetch",
        "/runs/run-1/mcp:memory",
    ]
