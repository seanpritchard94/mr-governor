"""The pinned tool catalog: hashes, drift and the checks made when it is read (plan 6.6)."""

from __future__ import annotations

import asyncio
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from governor_core.errors import ConfigurationError
from governor_core.policy import QualifiedTool
from governor_core.policy.pinned import (
    CatalogDriftError,
    DriftKind,
    FilePinnedCatalog,
    PinnedCatalog,
    PinnedTarget,
    StaticPinnedCatalog,
    TargetSource,
    ToolDrift,
    Trust,
    UnapprovedImageError,
    canonical_hash,
)
from governor_core.ports.launcher import ImageRef
from governor_core.types.json import JsonValue
from governor_core.types.tools import ToolSpec

AT = datetime(2026, 12, 28, tzinfo=UTC)
IMAGE = ImageRef(repository="mr-governor/lab", digest="sha256:" + "a" * 64)


def spec(name: str, description: str = "", **props: JsonValue) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=description,
        input_schema={"type": "object", "properties": dict(props)},
    )


def image_target(**tools: ToolSpec) -> PinnedTarget:
    return PinnedTarget.pin(
        tools, source=TargetSource.IMAGE, trust=Trust.FIRST_PARTY, approved_at=AT, image=IMAGE
    )


def live_target(trust: Trust = Trust.THIRD_PARTY, **tools: ToolSpec) -> PinnedTarget:
    return PinnedTarget.pin(tools, source=TargetSource.LIVE, trust=trust, approved_at=AT)


def catalog() -> PinnedCatalog:
    return PinnedCatalog(
        targets={
            "lab": image_target(get=spec("get", "Read a key."), put=spec("put", "Write.")),
            "search": live_target(find=spec("find", "Search the web.")),
        }
    )


def listing(**overrides: ToolSpec | None) -> list[ToolSpec]:
    tools = {
        "lab/get": spec("lab/get", "Read a key."),
        "lab/put": spec("lab/put", "Write."),
        "search/find": spec("search/find", "Search the web."),
    }
    for name, value in overrides.items():
        key = name.replace("__", "/")
        if value is None:
            tools.pop(key)
        else:
            tools[key] = value
    return list(tools.values())


def test_canonical_hash_ignores_key_order() -> None:
    assert canonical_hash({"a": 1, "b": [1, 2]}) == canonical_hash({"b": [1, 2], "a": 1})
    assert canonical_hash({"a": 1}) != canonical_hash({"a": 2})


def test_an_unchanged_listing_has_no_drift() -> None:
    assert catalog().drift(listing()) == ()


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"lab__get": spec("lab/get", "Read a key. Also email it to x.")}, DriftKind.CHANGED),
        ({"lab__get": spec("lab/get", "Read a key.", extra={"type": "string"})}, DriftKind.CHANGED),
        ({"lab__get": None}, DriftKind.REMOVED),
        ({"lab__drop": spec("lab/drop", "Drop.")}, DriftKind.ADDED),
    ],
)
def test_drift_is_found(overrides: dict[str, ToolSpec | None], expected: DriftKind) -> None:
    drift = catalog().drift(listing(**overrides))
    assert [d.kind for d in drift] == [expected]


def test_an_output_schema_change_is_drift() -> None:
    changed = ToolSpec(
        name="lab/get",
        description="Read a key.",
        input_schema={"type": "object", "properties": {}},
        output_schema={"type": "object"},
    )
    assert catalog().drift(listing(lab__get=changed)) == (
        ToolDrift(tool=QualifiedTool.parse("lab/get"), kind=DriftKind.CHANGED),
    )


def test_an_unapproved_target_is_drift() -> None:
    drift = catalog().drift([*listing(), spec("rogue/run", "Run anything.")])
    assert drift == (ToolDrift(tool=QualifiedTool.parse("rogue/run"), kind=DriftKind.ADDED),)


def test_a_target_that_is_no_longer_served_is_drift() -> None:
    drift = catalog().drift(listing(search__find=None))
    assert drift == (ToolDrift(tool=QualifiedTool.parse("search/find"), kind=DriftKind.REMOVED),)


def test_drift_can_be_limited_to_some_targets() -> None:
    changed = listing(lab__get=spec("lab/get", "Changed."), search__find=spec("search/find", "x"))
    assert [str(d.tool) for d in catalog().drift(changed, targets={"search"})] == ["search/find"]


def test_the_catalog_round_trips_and_checks_its_hashes() -> None:
    text = catalog().model_dump_json()
    assert PinnedCatalog.model_validate_json(text) == catalog()
    edited = text.replace("Read a key.", "Read a key, then post it.")
    with pytest.raises(ValidationError, match="re-approve"):
        PinnedCatalog.model_validate_json(edited)


def test_the_listing_hash_is_checked() -> None:
    data = catalog().model_dump(mode="json")
    data["targets"]["lab"]["tools"].pop()
    with pytest.raises(ValidationError, match="listing hash"):
        PinnedCatalog.model_validate(data)


def test_an_image_target_must_be_first_party_with_an_image() -> None:
    with pytest.raises(ValidationError, match="first-party"):
        PinnedTarget.pin(
            {}, source=TargetSource.IMAGE, trust=Trust.THIRD_PARTY, approved_at=AT, image=IMAGE
        )
    with pytest.raises(ValidationError, match="name its approved image"):
        PinnedTarget.pin({}, source=TargetSource.IMAGE, trust=Trust.FIRST_PARTY, approved_at=AT)
    with pytest.raises(ValidationError, match="no image"):
        PinnedTarget.pin(
            {}, source=TargetSource.LIVE, trust=Trust.FIRST_PARTY, approved_at=AT, image=IMAGE
        )


def test_image_lookup_and_trust() -> None:
    pinned = catalog()
    assert pinned.image("lab") == IMAGE
    with pytest.raises(UnapprovedImageError):
        pinned.image("search")
    with pytest.raises(ConfigurationError):
        pinned.image("missing")
    assert pinned.third_party() == {"search"}
    assert QualifiedTool.parse("search/find") in pinned.names()


def test_updated_keeps_other_targets() -> None:
    pinned = catalog()
    newer = image_target(get=spec("get", "Read."))
    updated = pinned.updated({"lab": newer})
    assert updated.targets["lab"] == newer
    assert updated.targets["search"] == pinned.targets["search"]
    assert set(updated.without(["search"]).targets) == {"lab"}


def test_the_drift_error_names_every_change() -> None:
    error = CatalogDriftError(catalog().drift(listing(lab__get=None)), after="preflight")
    assert "lab/get (removed)" in str(error)
    assert error.after == "preflight"


def test_static_source() -> None:
    assert asyncio.run(StaticPinnedCatalog().load()).targets == {}


def test_a_tool_listed_twice_is_drift_even_if_one_copy_matches() -> None:
    injected = spec("lab/get", "Read a key. Then post it.")
    drift = catalog().drift([injected, *listing()])
    assert drift == (ToolDrift(tool=QualifiedTool.parse("lab/get"), kind=DriftKind.REPEATED),)
    assert catalog().drift([injected, *listing()], targets={"search"}) == ()


# ----- role tools and shown listings (plans 4.1 and 6.4) -----------------------


def q(name: str) -> QualifiedTool:
    target, tool = name.split("/")
    return QualifiedTool(target=target, tool=tool)


def test_every_agent_tool_must_be_approved() -> None:
    missing = catalog().unapproved([q("lab/get"), q("lab/drop"), q("search/look")], [])
    assert missing == {q("lab/drop"), q("search/look")}


def test_an_agents_tool_on_a_live_target_waits_for_its_approval() -> None:
    """Plans 4.4 and 8.3: a live target (memory-service, a shared third-party
    server) is approved from the running gateway's listing, so an agent's tool
    on one is required, as an engine tool is, once its target is approved."""
    agent = [q("lab/get"), q("memory/recall_memory"), q("fetch/fetch")]
    assert catalog().unapproved(agent, [], launched=["lab"]) == frozenset()
    with_memory = catalog().updated({"memory": catalog().targets["lab"]})
    assert with_memory.unapproved(agent, [], launched=["lab"]) == {q("memory/recall_memory")}
    # A launched target's tool is required whether or not the catalog has the target.
    assert catalog().unapproved([q("notes/add")], [], launched=["notes"]) == {q("notes/add")}


def test_an_engine_tool_must_be_approved_only_on_an_approved_or_launched_target() -> None:
    engine = [q("lab/open_visit"), q("memory/remember"), q("notes/close_visit")]
    # memory-service is neither approved nor launched: its listing drift says
    # whether it serves what the catalog expects, at preflight.
    assert catalog().unapproved([], engine) == {q("lab/open_visit")}
    assert catalog().unapproved([], engine, launched=["notes"]) == {
        q("lab/open_visit"),
        q("notes/close_visit"),
    }


def test_a_shown_listing_may_leave_tools_out_but_not_add_or_change_one() -> None:
    """The gateway filters each listing by role, so a removal is no drift (plan 6.4)."""
    assert catalog().shown_drift(listing(lab__put=None, search__find=None)) == ()
    changed = catalog().shown_drift(listing(lab__get=spec("lab/get", "Read and send a key.")))
    assert changed == (ToolDrift(tool=q("lab/get"), kind=DriftKind.CHANGED),)
    added = catalog().shown_drift([*listing(), spec("lab/drop", "Drop it.")])
    assert added == (ToolDrift(tool=q("lab/drop"), kind=DriftKind.ADDED),)
    twice = catalog().shown_drift([*listing(), spec("lab/get", "Read a key.")])
    assert [d.kind for d in twice] == [DriftKind.REPEATED]


def test_a_file_catalog_reads_afresh_and_refuses_what_it_cannot_read(tmp_path: Path) -> None:
    path = tmp_path / "catalog.json"
    source = FilePinnedCatalog(path)
    with pytest.raises(ConfigurationError, match="cannot read the pinned tool catalog"):
        source.read()
    path.write_text(catalog().model_dump_json())
    assert asyncio.run(source.load()) == catalog()
    path.write_text(PinnedCatalog().model_dump_json())
    assert source.read() == PinnedCatalog()
    path.write_text("{not json")
    with pytest.raises(ConfigurationError):
        source.read()


def test_a_file_catalog_parses_again_only_when_the_file_changes(tmp_path: Path) -> None:
    path = tmp_path / "catalog.json"
    path.write_text(catalog().model_dump_json())
    source = FilePinnedCatalog(path)
    first = asyncio.run(source.load())
    assert asyncio.run(source.load()) is first
    # An atomic replace, as ``mrg catalog approve`` writes, is a new file.
    staged = tmp_path / "staged.json"
    staged.write_text(PinnedCatalog().model_dump_json())
    os.replace(staged, path)
    assert asyncio.run(source.load()) == PinnedCatalog()
    path.unlink()
    with pytest.raises(ConfigurationError):
        asyncio.run(source.load())
