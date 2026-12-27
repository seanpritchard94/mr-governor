"""The policy model: qualified names, the deny overlay, the catalog and engine roles."""

import pytest
from pydantic import ValidationError

from governor_core.policy import (
    CATALOG_ROLE,
    Action,
    PolicyModel,
    QualifiedTool,
    Role,
    RoleKind,
    ToolCatalog,
    build_engine_role,
)


def q(text: str) -> QualifiedTool:
    return QualifiedTool.parse(text)


def qs(*texts: str) -> frozenset[QualifiedTool]:
    return frozenset(q(t) for t in texts)


@pytest.fixture
def policy() -> PolicyModel:
    cleaning = Role(
        name="ds.cleaning", kind=RoleKind.AGENT, tools=qs("ds-tools/get_stats", "ds-tools/resample")
    )
    engine = Role(name="ds.engine", kind=RoleKind.ENGINE, tools=qs("memory/remember"))
    return PolicyModel(
        roles={r.name: r for r in (cleaning, engine)},
        catalog=qs("ds-tools/get_stats", "ds-tools/resample", "memory/remember", "web/search"),
    )


# ----- qualified names -------------------------------------------------------------


def test_qualified_name_round_trips() -> None:
    tool = q("ds-tools/get_stats")
    assert (tool.target, tool.tool) == ("ds-tools", "get_stats")
    assert str(tool) == "ds-tools/get_stats"
    assert tool.model_dump_json() == '"ds-tools/get_stats"'
    assert QualifiedTool.model_validate({"target": "ds-tools", "tool": "get_stats"}) == tool


def test_qualified_names_are_values() -> None:
    assert q("a/x") == q("a/x")
    assert len({q("a/x"), q("a/x"), q("b/x")}) == 2


@pytest.mark.parametrize("text", ["get_stats", "ds_tools/x", "/x", "a/", "a/b c", "A/x"])
def test_rejects_malformed_names(text: str) -> None:
    with pytest.raises(ValidationError):
        q(text)


# ----- roles and the deny overlay ----------------------------------------------------


def test_a_role_lists_and_calls_its_tools(policy: PolicyModel) -> None:
    assert policy.callable_tools("ds.cleaning") == qs("ds-tools/get_stats", "ds-tools/resample")
    assert policy.allows("ds.cleaning", q("ds-tools/get_stats"))
    assert policy.allows("ds.cleaning", q("ds-tools/get_stats"), Action.LIST)
    assert not policy.allows("ds.cleaning", q("memory/remember"))


def test_deny_narrows(policy: PolicyModel) -> None:
    deny = qs("ds-tools/resample")
    assert policy.callable_tools("ds.cleaning", deny) == qs("ds-tools/get_stats")
    assert not policy.allows("ds.cleaning", q("ds-tools/resample"), deny=deny)
    assert not policy.allows("ds.cleaning", q("ds-tools/resample"), Action.LIST, deny=deny)


def test_deny_never_widens(policy: PolicyModel) -> None:
    # Naming a tool outside the role in `deny` grants nothing.
    deny = qs("memory/remember", "web/search")
    assert policy.callable_tools("ds.cleaning", deny) == policy.callable_tools("ds.cleaning")
    assert not policy.allows("ds.cleaning", q("web/search"), deny=deny)


def test_an_unknown_role_holds_nothing(policy: PolicyModel) -> None:
    assert policy.callable_tools("ds.unknown") == frozenset()
    assert not policy.allows("ds.unknown", q("ds-tools/get_stats"), Action.LIST)


# ----- the catalog role ---------------------------------------------------------------


def test_the_catalog_role_lists_everything_and_calls_nothing(policy: PolicyModel) -> None:
    assert policy.visible_tools(CATALOG_ROLE) == policy.catalog
    assert policy.callable_tools(CATALOG_ROLE) == frozenset()
    for tool in policy.catalog:
        assert policy.allows(CATALOG_ROLE, tool, Action.LIST)
        assert not policy.allows(CATALOG_ROLE, tool, Action.CALL)


def test_no_declared_role_may_take_the_catalog_name() -> None:
    with pytest.raises(ValidationError, match="reserved"):
        Role(name=CATALOG_ROLE, kind=RoleKind.AGENT, tools=frozenset())


def test_roles_must_be_filed_under_their_names() -> None:
    role = Role(name="a", kind=RoleKind.AGENT, tools=frozenset())
    with pytest.raises(ValidationError, match="filed under"):
        PolicyModel(roles={"b": role}, catalog=frozenset())


# ----- engine roles ---------------------------------------------------------------------


def test_an_engine_role_combines_listed_control_plane_and_declared_tools() -> None:
    role = build_engine_role(
        "ds.engine",
        listed=qs("memory/remember"),
        control_plane=qs("ds-tools/cancel_jobs"),
        declared=qs("ds-tools/seed_config", "memory/remember"),
    )
    assert role.kind is RoleKind.ENGINE
    assert role.tools == qs("memory/remember", "ds-tools/cancel_jobs", "ds-tools/seed_config")


# ----- the catalog input -------------------------------------------------------------------


def test_catalog_marks_engine_only_tools() -> None:
    catalog = ToolCatalog.of(["a/x"], engine_only=["a/seed"])
    assert catalog.names() == qs("a/x", "a/seed")
    assert catalog.engine_only() == qs("a/seed")


def test_catalog_rejects_a_tool_listed_twice() -> None:
    with pytest.raises(ValidationError, match="listed twice"):
        ToolCatalog.of(["a/x"], engine_only=["a/x"])
