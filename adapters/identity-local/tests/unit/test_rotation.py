"""The rotation plan: publish ahead, sign in turn, retire once every token has expired."""

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from governor_identity_local.rotation import (
    KeyRecord,
    RotationPolicy,
    plan_rotation,
    signing_key,
)

T0 = datetime(2026, 12, 27, tzinfo=UTC)
POLICY = RotationPolicy(
    rotate_every=timedelta(days=7),
    publish_ahead=timedelta(minutes=10),
    max_token_ttl=timedelta(hours=1),
)


def key(kid: str, created: datetime, active: datetime | None = None) -> KeyRecord:
    return KeyRecord(kid=kid, created_at=created, active_from=active or created)


def test_a_fresh_volume_gets_a_key_that_signs_at_once() -> None:
    plan = plan_rotation([], T0, POLICY)
    assert plan.create_active_from == T0
    assert plan.retire == ()


def test_nothing_to_do_while_the_key_is_young() -> None:
    plan = plan_rotation([key("a", T0)], T0 + timedelta(days=1), POLICY)
    assert plan.create_active_from is None and plan.retire == ()


def test_the_next_key_is_published_ahead_of_use() -> None:
    now = T0 + timedelta(days=7) - timedelta(minutes=10)
    plan = plan_rotation([key("a", T0)], now, POLICY)
    assert plan.create_active_from == now + POLICY.publish_ahead


def test_a_pending_key_is_not_created_twice_and_does_not_sign_early() -> None:
    now = T0 + timedelta(days=7)
    records = [key("a", T0), key("b", now - timedelta(minutes=1), now + timedelta(minutes=9))]
    plan = plan_rotation(records, now, POLICY)
    assert plan.create_active_from is None
    assert signing_key(records, now) == records[0]
    assert signing_key(records, now + timedelta(minutes=9)) == records[1]


def test_the_old_key_is_retired_once_its_last_token_has_expired() -> None:
    switch = T0 + timedelta(days=7)
    records = [key("a", T0), key("b", switch - timedelta(minutes=10), switch)]
    just_before = plan_rotation(
        records, switch + POLICY.max_token_ttl - timedelta(seconds=1), POLICY
    )
    assert just_before.retire == ()
    assert plan_rotation(records, switch + POLICY.max_token_ttl, POLICY).retire == ("a",)


def test_policy_and_record_validation() -> None:
    with pytest.raises(ValidationError, match="publish_ahead must be shorter"):
        RotationPolicy(
            rotate_every=timedelta(minutes=5),
            publish_ahead=timedelta(minutes=10),
            max_token_ttl=timedelta(hours=1),
        )
    with pytest.raises(ValidationError, match="must be positive"):
        RotationPolicy(
            rotate_every=timedelta(days=1),
            publish_ahead=timedelta(minutes=10),
            max_token_ttl=timedelta(0),
        )
    with pytest.raises(ValidationError, match="cannot sign before it exists"):
        key("a", T0, T0 - timedelta(seconds=1))
    with pytest.raises(ValidationError):
        key("../escape", T0)
