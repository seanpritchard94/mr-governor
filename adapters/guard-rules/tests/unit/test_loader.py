"""The entry points, through the core's registry: the path guard-service uses."""

import asyncio

import pytest

from governor_core.ports.guard import GUARD_PORT, Allow, Block, GuardInput, GuardPoint
from governor_core.registry import AdapterOptions, AdapterOptionsError, Registry
from governor_guard_rules import RegexGuard, SizeLimitGuard


def test_both_guards_are_found_by_entry_point() -> None:
    registry = Registry(GUARD_PORT)
    regex = registry.create("regex", {"rule_sets": ["injection-markers"]})
    size = registry.create("size-limit", {"max_chars": 4})
    assert isinstance(regex, RegexGuard)
    assert isinstance(size, SizeLimitGuard)
    item = GuardInput(point=GuardPoint.INBOUND_CONTEXT, content="[INST]")
    assert isinstance(asyncio.run(regex.check(item)), Block)
    assert isinstance(asyncio.run(size.check(item)), Block)
    assert asyncio.run(size.check(item.model_copy(update={"content": "abcd"}))) == Allow()


@pytest.mark.parametrize(
    ("name", "options"), [("regex", {"rule_sets": ["nope"]}), ("size-limit", {})]
)
def test_bad_options_are_fatal(name: str, options: AdapterOptions) -> None:
    with pytest.raises(AdapterOptionsError):
        Registry(GUARD_PORT).create(name, options)
