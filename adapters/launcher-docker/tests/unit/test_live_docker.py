"""The launcher against a real Docker daemon and a real agentgateway (opt in).

Unit tests run with no network, so this module is skipped unless
``MRG_LIVE_DOCKER=1``. It also needs two local images:

- ``MRG_LIVE_TOOL_IMAGE``: an MCP server with a ``HEALTHCHECK``, serving
  streamable HTTP on port 8000 at ``/mcp`` (spike S1's stub,
  ``spike-s1-stub:local``, is one);
- ``MRG_LIVE_GATEWAY_IMAGE``: agentgateway, by default
  ``cr.agentgateway.dev/agentgateway:v1.8.1``.

It creates a network, a run-store volume and a pass-through gateway (as
Phase 1's compose stack will run it), launches a run's tool server under a
128-character run id, calls ``initialize`` through the run's endpoint, checks
the container's mounts and its own network (the container and the gateway,
nothing else), and removes everything again.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import httpx2
import pytest

from governor_core.ports.launcher import ImageRef, LaunchRequest
from governor_launcher_docker import DockerLauncher, HttpDockerEngine
from governor_launcher_docker.gateway import INITIALIZE, AgentgatewayRegistrar
from governor_launcher_docker.options import DockerLauncherOptions

pytestmark = pytest.mark.skipif(
    os.environ.get("MRG_LIVE_DOCKER") != "1", reason="set MRG_LIVE_DOCKER=1 to run"
)

GATEWAY_CONFIG = """\
config:
  adminAddr: 0.0.0.0:15000
gateways:
  mcp:
    port: 3000
mcp:
  gateways: mcp
  prefixMode: always
  targets: []
"""


def _docker(*args: str) -> str:
    return subprocess.run(
        ["docker", *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _port(container: str, port: int) -> int:
    return int(_docker("port", container, f"{port}/tcp").splitlines()[0].rsplit(":", 1)[1])


@pytest.fixture
def stack(tmp_path: Path) -> Iterator[dict[str, str]]:
    suffix = secrets.token_hex(4)
    names = {
        "network": f"mrg-live-{suffix}",
        "volume": f"mrg-live-store-{suffix}",
        "gateway": f"mrg-live-gw-{suffix}",
        # The longest run id the core accepts: one run of 124 characters that no
        # DNS label can hold, then characters a label cannot carry, so the real
        # daemon and gateway must resolve the derived alias (review queue, 1.8).
        "run": f"Live-{suffix}-".ljust(124, "x") + "._.x",
    }
    config_dir = tmp_path / "gateway"
    config_dir.mkdir()
    (config_dir / "config.yaml").write_text(GATEWAY_CONFIG)
    config_dir.chmod(0o777)
    (config_dir / "config.yaml").chmod(0o666)
    gateway_image = os.environ.get(
        "MRG_LIVE_GATEWAY_IMAGE", "cr.agentgateway.dev/agentgateway:v1.8.1"
    )
    _docker("network", "create", names["network"])
    _docker("volume", "create", names["volume"])
    try:
        # The engine creates the run's directories in its own mount of the volume;
        # this test runs on the host, so a helper container does it.
        _docker(
            "run", "--rm", "--user", "0", "-v", f"{names['volume']}:/v", "--entrypoint", "sh",
            os.environ["MRG_LIVE_TOOL_IMAGE"], "-c",
            f"mkdir -p /v/results/{names['run']} /v/checkpoints/{names['run']} /v/runs/x"
            " && chown -R 10001 /v",
        )  # fmt: skip
        _docker(
            "run", "-d", "--name", names["gateway"], "--network", names["network"],
            "-v", f"{config_dir}:/gateway", "-p", "127.0.0.1::15000", "-p", "127.0.0.1::3000",
            gateway_image, "-f", "/gateway/config.yaml",
        )  # fmt: skip
        names["admin"] = f"http://127.0.0.1:{_port(names['gateway'], 15000)}"
        names["mcp"] = f"http://127.0.0.1:{_port(names['gateway'], 3000)}"
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                httpx2.get(f"{names['admin']}/config_dump", timeout=1)
                break
            except httpx2.HTTPError:
                time.sleep(0.3)
        yield names
    finally:
        subprocess.run(["docker", "rm", "-f", names["gateway"]], capture_output=True)
        subprocess.run(["docker", "rm", "-f", f"mrg-ds-tools-{names['run']}"], capture_output=True)
        subprocess.run(
            ["docker", "network", "rm", "-f", f"mrg-ds-tools-{names['run']}"], capture_output=True
        )
        subprocess.run(["docker", "volume", "rm", "-f", names["volume"]], capture_output=True)
        subprocess.run(["docker", "network", "rm", names["network"]], capture_output=True)


def test_launch_through_a_real_daemon_and_gateway(stack: dict[str, str], tmp_path: Path) -> None:
    image = os.environ["MRG_LIVE_TOOL_IMAGE"]
    image_id = _docker("image", "inspect", "--format", "{{.Id}}", image)
    repository = image.rsplit(":", 1)[0]
    options = DockerLauncherOptions.model_validate(
        {
            "network": {"gateway_container": stack["gateway"]},
            "scheme": "http",
            "port": 8000,
            "env": {"SERVER_NAME": "ds-tools-live", "TOOLSET": "ds-tools"},
            "run_store": {"volume": stack["volume"], "local_root": str(tmp_path / "store")},
            "gateway": {"admin_url": stack["admin"], "mcp_url": stack["mcp"]},
            "health_timeout_seconds": 60,
        }
    )
    launcher = DockerLauncher(
        options,
        docker=HttpDockerEngine(
            socket_path=os.environ.get("MRG_DOCKER_SOCKET", options.docker_socket)
        ),
        gateway=AgentgatewayRegistrar(
            admin_url=options.gateway.admin_url,
            mcp_url=options.gateway.mcp_url,
            clock=time.monotonic,
            sleep=asyncio.sleep,
        ),
        clock=time.monotonic,
        sleep=asyncio.sleep,
    )
    run_id = stack["run"]

    async def body() -> tuple[int, int, list[dict[str, object]], list[str]]:
        launched = await launcher.launch(
            LaunchRequest(
                run_id=run_id,
                target="ds-tools",
                image=ImageRef(repository=repository, digest=image_id),
                options={"dataset": "/data/train.csv"},
            )
        )
        async with httpx2.AsyncClient(trust_env=False) as client:
            served = await client.post(
                str(launched.endpoint),
                json=INITIALIZE,
                headers={"accept": "application/json, text/event-stream"},
            )
        mounts = json.loads(_docker("inspect", "--format", "{{json .Mounts}}", launched.handle))
        attached = sorted(
            json.loads(
                _docker("network", "inspect", "--format", "{{json .Containers}}", launched.handle)
            ).values(),
            key=lambda e: e["Name"],
        )
        await launcher.remove(launched)
        async with httpx2.AsyncClient(trust_env=False) as client:
            for _ in range(50):
                gone = await client.post(str(launched.endpoint), json=INITIALIZE)
                if gone.status_code == 404:
                    break
                await asyncio.sleep(0.2)
        await launcher.remove(launched)  # idempotent against the real gateway and daemon
        await launcher.aclose()
        return served.status_code, gone.status_code, mounts, [e["Name"] for e in attached]

    served, gone, mounts, attached = asyncio.run(body())
    assert attached == sorted([stack["gateway"], f"mrg-ds-tools-{run_id}"])
    assert served == 200
    assert gone == 404
    by_target = {str(m["Destination"]): m for m in mounts}
    assert by_target["/runstore/results"]["RW"] is False
    assert by_target[f"/runstore/results/{run_id}"]["RW"] is True
    assert by_target[f"/runstore/checkpoints/{run_id}"]["RW"] is True
    assert not any("/runs" in d for d in by_target if d.startswith("/runstore/runs"))
    remaining = _docker(
        "ps", "-a", "--filter", f"name=mrg-ds-tools-{run_id}", "--format", "{{.ID}}"
    )
    assert remaining == ""
    networks = _docker(
        "network", "ls", "--filter", f"name=mrg-ds-tools-{run_id}", "--format", "{{.ID}}"
    )
    assert networks == ""
