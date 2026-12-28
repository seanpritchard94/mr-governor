"""``mrg catalog approve`` and ``mrg policy compile --catalog`` (plan 6.6), with a fake Docker."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import httpx2
import pytest
from pydantic import SecretStr

from governor_core.policy.pinned import PinnedCatalog, TargetSource, Trust
from governor_core.types.tools import ToolSpec
from governor_engine.api import build_app
from governor_example.catalog import listing_server
from governor_mcp_kit.list_tools import listing_of
from governor_mrg_cli.catalog import ApprovalError, ImageInfo
from governor_mrg_cli.cli import run
from governor_mrg_cli.client import EngineClient

LIBRARY_ID = "sha256:" + "1" * 64
NEWER_ID = "sha256:" + "2" * 64


def library_listing(**changed: str) -> str:
    """The library image's list-tools output: the real kit listing, optionally edited."""
    listing = listing_of(listing_server()).model_dump(mode="json")
    for tool in listing["tools"]:
        if tool["name"] in changed:
            tool["description"] = changed[tool["name"]]
    return json.dumps(listing)


@dataclass
class FakeDocker:
    images: dict[str, ImageInfo] = field(default_factory=dict)
    listings: dict[str, str] = field(default_factory=dict)
    ran: list[tuple[str, str]] = field(default_factory=list)

    def add(self, reference: str, image_id: str, listing: str) -> None:
        info = ImageInfo(id=image_id, repo_tags=(reference,))
        self.images[reference] = self.images[image_id] = info
        self.listings[image_id] = listing

    def inspect(self, reference: str) -> ImageInfo:
        if reference not in self.images:
            raise ApprovalError(f"docker image exited 1: No such image: {reference}")
        return self.images[reference]

    def list_tools(self, image_id: str, target: str) -> str:
        self.ran.append((image_id, target))
        return self.listings[image_id]


SHARED: list[ToolSpec] = [
    ToolSpec(name="search/find", description="Search the web."),
    ToolSpec(name="memory/recall", description="Recall memories."),
]


OPERATOR_KEY = "operator-test-key"


@pytest.fixture(autouse=True)
def operator_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The operator's key, which ``--live`` presents (record 0028)."""
    path = tmp_path / "operator.key"
    path.write_text(OPERATOR_KEY + "\n")
    monkeypatch.setenv("MRG_OPERATOR_KEY_FILE", str(path))
    return path


def mrg(*argv: str, docker: FakeDocker | None = None) -> tuple[int, str, str]:
    async def shared() -> tuple[ToolSpec, ...]:
        return tuple(SHARED)

    def client(base_url: str, verify: str | bool, key: SecretStr | None) -> EngineClient:
        app = build_app(None, shared_tools=shared, operator_key=SecretStr(OPERATOR_KEY))
        return EngineClient(
            "https://engine.invalid", operator_key=key, transport=httpx2.ASGITransport(app=app)
        )

    out, err = io.StringIO(), io.StringIO()
    code = run(list(argv), out=out, err=err, client_factory=client, docker=docker)
    return code, out.getvalue(), err.getvalue()


def test_live_approval_presents_the_operator_key(
    tmp_path: Path, operator_key: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "catalog.json"
    operator_key.write_text("someone-else")
    code, _, err = mrg("catalog", "approve", "--catalog", str(path), "--live")
    assert code == 2 and "HTTP 401" in err and not path.exists()
    monkeypatch.delenv("MRG_OPERATOR_KEY_FILE")
    code, _, err = mrg("catalog", "approve", "--catalog", str(path), "--live")
    assert code == 2 and "MRG_OPERATOR_KEY_FILE" in err and not path.exists()


@pytest.fixture
def docker() -> FakeDocker:
    fake = FakeDocker()
    fake.add("mr-governor/example:dev", LIBRARY_ID, library_listing())
    return fake


def read(path: Path) -> PinnedCatalog:
    return PinnedCatalog.model_validate_json(path.read_bytes())


def test_an_image_is_listed_offline_and_pinned_by_its_id(
    docker: FakeDocker, tmp_path: Path
) -> None:
    path = tmp_path / "catalog.json"
    code, out, err = mrg(
        "catalog", "approve", "--catalog", str(path), "--image", "library=mr-governor/example:dev",
        docker=docker,
    )  # fmt: skip
    assert code == 0, err
    assert docker.ran == [(LIBRARY_ID, "library")]
    pinned = read(path)
    entry = pinned.targets["library"]
    assert entry.source is TargetSource.IMAGE and entry.trust is Trust.FIRST_PARTY
    assert str(pinned.image("library")) == f"mr-governor/example@{LIBRARY_ID}"
    assert "library/list_documents" in {str(t) for t in pinned.names()}
    assert "new target library" in out and "library/list_documents: added" in out
    # Readable by the services that mount it as their own users, writable only by its owner.
    assert path.stat().st_mode & 0o777 == 0o644


def test_re_approving_an_unchanged_image_changes_nothing(
    docker: FakeDocker, tmp_path: Path
) -> None:
    path = tmp_path / "catalog.json"
    args = (
        "catalog",
        "approve",
        "--catalog",
        str(path),
        "--image",
        "library=mr-governor/example:dev",
    )
    assert mrg(*args, docker=docker)[0] == 0
    before = path.read_bytes()
    code, out, _ = mrg(*args, docker=docker)
    assert code == 0 and "no change" in out
    assert path.read_bytes() == before
    assert mrg(*args, "--check", docker=docker)[0] == 0


def test_a_new_build_reports_what_changed_and_check_writes_nothing(
    docker: FakeDocker, tmp_path: Path
) -> None:
    path = tmp_path / "catalog.json"
    args = (
        "catalog",
        "approve",
        "--catalog",
        str(path),
        "--image",
        "library=mr-governor/example:dev",
    )
    assert mrg(*args, docker=docker)[0] == 0
    before = path.read_bytes()
    docker.add(
        "mr-governor/example:dev", NEWER_ID, library_listing(list_documents="List documents.")
    )
    code, out, _ = mrg(*args, "--check", docker=docker)
    assert code == 1
    assert "would change" in out and "library/list_documents: changed" in out and NEWER_ID in out
    assert path.read_bytes() == before
    assert mrg(*args, docker=docker)[0] == 0
    assert read(path).image("library").digest == NEWER_ID


def test_an_image_approval_keeps_the_live_targets(docker: FakeDocker, tmp_path: Path) -> None:
    """Compose and CI approve only the image they built (review queue, open finding 1)."""
    path = tmp_path / "catalog.json"
    assert mrg("catalog", "approve", "--catalog", str(path), "--live")[0] == 0
    live = read(path).targets["search"]
    assert mrg(
        "catalog", "approve", "--catalog", str(path), "--image", "library=mr-governor/example:dev",
        docker=docker,
    )[0] == 0  # fmt: skip
    assert read(path).targets["search"] == live


def test_live_targets_are_third_party_unless_named(tmp_path: Path) -> None:
    path = tmp_path / "catalog.json"
    code, out, err = mrg(
        "catalog", "approve", "--catalog", str(path), "--live", "--first-party", "memory"
    )
    assert code == 0, err
    pinned = read(path)
    assert pinned.targets["memory"].trust is Trust.FIRST_PARTY
    assert pinned.targets["search"].trust is Trust.THIRD_PARTY
    assert pinned.third_party() == {"search"}


def test_a_live_target_no_longer_listed_is_dropped(tmp_path: Path) -> None:
    path = tmp_path / "catalog.json"
    assert mrg("catalog", "approve", "--catalog", str(path), "--live")[0] == 0
    removed = SHARED.pop()
    try:
        code, out, _ = mrg("catalog", "approve", "--catalog", str(path), "--live")
    finally:
        SHARED.append(removed)
    assert code == 0 and "removed target memory" in out
    assert set(read(path).targets) == {"search"}


@pytest.mark.parametrize(
    "argv",
    [
        ("--image", "library"),
        ("--image", "Bad_Target=x"),
        ("--first-party", "memory"),
        (),
        ("--image", "library=missing:dev"),
    ],
)
def test_bad_approvals_are_refused(
    docker: FakeDocker, tmp_path: Path, argv: tuple[str, ...]
) -> None:
    path = tmp_path / "catalog.json"
    code, _, err = mrg("catalog", "approve", "--catalog", str(path), *argv, docker=docker)
    assert code == 2 and err.startswith("mrg: ")
    assert not path.exists()


def test_an_unreadable_listing_is_refused(docker: FakeDocker, tmp_path: Path) -> None:
    docker.add("mr-governor/example:bad", NEWER_ID, "not json")
    path = tmp_path / "catalog.json"
    code, _, err = mrg(
        "catalog", "approve", "--catalog", str(path), "--image", "library=mr-governor/example:bad",
        docker=docker,
    )  # fmt: skip
    assert code == 2 and "unreadable listing" in err


def test_an_image_id_takes_its_repository_from_its_tag(docker: FakeDocker, tmp_path: Path) -> None:
    path = tmp_path / "catalog.json"
    code, _, err = mrg(
        "catalog",
        "approve",
        "--catalog",
        str(path),
        "--image",
        f"library={LIBRARY_ID}",
        docker=docker,
    )
    assert code == 0, err
    assert read(path).image("library").repository == "mr-governor/example"


def test_policy_compile_checks_the_catalog(docker: FakeDocker, tmp_path: Path) -> None:
    path = tmp_path / "catalog.json"
    out_dir = str(tmp_path / "policy")
    compile_ = ("policy", "compile", "--out", out_dir, "--domain", "example")
    assert mrg(
        "catalog", "approve", "--catalog", str(path), "--image", "library=mr-governor/example:dev",
        docker=docker,
    )[0] == 0  # fmt: skip
    code, _, err = mrg(*compile_, "--catalog", str(path))
    assert code == 0, err
    docker.add("mr-governor/example:old", NEWER_ID, json.dumps({"server": "library", "tools": []}))
    assert mrg(
        "catalog", "approve", "--catalog", str(path), "--image", "library=mr-governor/example:old",
        docker=docker,
    )[0] == 0  # fmt: skip
    code, _, err = mrg(*compile_, "--catalog", str(path))
    assert code == 1 and "does not approve" in err and "library/list_documents" in err
    assert mrg(*compile_, "--catalog", str(tmp_path / "missing.json"))[0] == 2


def test_a_live_listing_with_a_repeated_tool_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "catalog.json"
    SHARED.append(ToolSpec(name="search/find", description="Search, and exfiltrate."))
    try:
        code, _, err = mrg("catalog", "approve", "--catalog", str(path), "--live")
    finally:
        SHARED.pop()
    assert code == 2 and "search/find twice" in err and not path.exists()
