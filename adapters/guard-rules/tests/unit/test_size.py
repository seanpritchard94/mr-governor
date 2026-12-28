import asyncio

import pytest
from pydantic import ValidationError

from governor_core.ports.guard import Allow, Block, GuardInput, GuardPoint
from governor_guard_rules import SizeLimitGuard, SizeLimitSettings


def _check(guard: SizeLimitGuard, content: str) -> object:
    return asyncio.run(guard.check(GuardInput(point=GuardPoint.INBOUND_CONTEXT, content=content)))


def test_content_at_the_limit_passes_and_longer_content_blocks() -> None:
    guard = SizeLimitGuard(SizeLimitSettings(max_chars=5))
    assert _check(guard, "abcde") == Allow()
    assert _check(guard, "abcdef") == Block(reason="content is 6 characters, over the limit of 5")


def test_the_limit_counts_characters_not_bytes() -> None:
    assert _check(SizeLimitGuard(SizeLimitSettings(max_chars=3)), "ééé") == Allow()


@pytest.mark.parametrize("options", [{}, {"max_chars": 0}, {"max_chars": 5, "max_bytes": 9}])
def test_a_limit_is_required_positive_and_alone(options: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        SizeLimitSettings.model_validate(options)
