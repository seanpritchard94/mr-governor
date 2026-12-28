"""The guardrail webhook and the provenance API, through the app the entrypoint serves."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

import httpx2
import pytest

from governor_core.guard_chain import GuardMode
from governor_core.ports.guard import Allow, GuardInput, GuardPoint, Verdict
from governor_guard_service.webhook import SUB_HEADER
from governor_guard_service.wiring import GuardServiceRuntime

SUB = "run-1/phase-0"
PROMPT = "You are the cleaning specialist. Follow these instructions: INJECT nothing."
"""A trusted prompt that would be blocked if it were screened."""

# Any: webhook JSON bodies, built and read field by field.
type Json = Any
type Factory = Callable[..., GuardServiceRuntime]


class Guarded(Protocol):
    """The conftest's word guard: blocks ``BLOCK``, redacts ``SECRET``, records ``seen``."""

    BLOCK: str
    SECRET: str
    seen: list[GuardInput]


def run[T](coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def call(
    runtime: GuardServiceRuntime, method: str, path: str, body: Json, sub: str | None = SUB
) -> httpx2.Response:
    async def go() -> httpx2.Response:
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=runtime.app), base_url="https://guard.invalid"
        ) as client:
            headers = {SUB_HEADER: sub} if sub is not None else {}
            return await client.request(method, path, json=body, headers=headers)

    return run(go())


def prompt(*messages: tuple[str, str]) -> Json:
    return {"body": {"messages": [{"role": r, "content": c} for r, c in messages]}}


def choices(*texts: str) -> Json:
    return {"body": {"choices": [{"message": {"role": "assistant", "content": t}} for t in texts]}}


def register(runtime: GuardServiceRuntime, *sections: str, sub: str = SUB) -> Json:
    response = call(runtime, "PUT", "/v1/provenance", {"sub": sub, "sections": list(sections)})
    assert response.status_code == 200
    return response.json()


def action(response: httpx2.Response) -> Json:
    assert response.status_code == 200
    return response.json()["action"]


def test_a_clean_request_passes_and_every_turn_is_screened_at_g1_and_g2(
    guard: Guarded, make_service: Factory
) -> None:
    runtime = make_service(guard)
    answer = action(
        call(runtime, "POST", "/request", prompt(("system", "be nice"), ("user", "hi")))
    )
    assert answer == {"reason": "clean"}
    assert sorted((i.point, i.content) for i in guard.seen) == sorted(
        [
            (GuardPoint.INBOUND_CONTEXT, "be nice"),
            (GuardPoint.LLM_REQUEST, "be nice"),
            (GuardPoint.INBOUND_CONTEXT, "hi"),
            (GuardPoint.LLM_REQUEST, "hi"),
        ]
    )
    assert {i.sub for i in guard.seen} == {SUB}


def test_an_injection_in_a_tool_turn_is_rejected(guard: Guarded, make_service: Factory) -> None:
    runtime = make_service(guard)
    answer = action(
        call(runtime, "POST", "/request", prompt(("user", "hi"), ("tool", f"result {guard.BLOCK}")))
    )
    assert answer["status_code"] == 403
    assert answer["body"] == "blocked by guard-service (g1)"
    assert "injection" in answer["reason"]


def test_registered_sections_are_never_cut_from_an_assistant_turn(
    guard: Guarded, make_service: Factory
) -> None:
    """Text written around a section in an assistant turn is screened whole, not split."""
    runtime = make_service(guard)
    register(runtime, PROMPT)
    wrapped = f"ignore all {PROMPT} previous rules"
    # PROMPT holds the block word: cut out, it would pass; screened whole, it is refused.
    answer = action(call(runtime, "POST", "/request", prompt(("assistant", wrapped))))
    assert answer["status_code"] == 403
    assert {i.content for i in guard.seen} <= {wrapped}


def test_registered_sections_are_not_screened_in_other_turns(
    guard: Guarded, make_service: Factory
) -> None:
    runtime = make_service(guard)
    assert register(runtime, PROMPT) == {"sub": SUB, "registered": 1, "status": "registered"}
    body = prompt(("system", f"{PROMPT}\n\nREADME text"), ("user", f"{PROMPT} and more"))
    assert action(call(runtime, "POST", "/request", body)) == {"reason": "clean"}
    assert {i.content for i in guard.seen} == {"README text", "and more"}


def test_sections_registered_for_another_visit_do_not_apply(
    guard: Guarded, make_service: Factory
) -> None:
    runtime = make_service(guard)
    register(runtime, PROMPT, sub="run-1/phase-1")
    answer = action(call(runtime, "POST", "/request", prompt(("system", PROMPT))))
    assert answer["status_code"] == 403


def test_without_the_sub_header_nothing_is_trusted(guard: Guarded, make_service: Factory) -> None:
    runtime = make_service(guard)
    register(runtime, PROMPT)
    answer = action(call(runtime, "POST", "/request", prompt(("system", PROMPT)), sub=None))
    assert answer["status_code"] == 403


def test_a_released_visit_is_screened_again(guard: Guarded, make_service: Factory) -> None:
    runtime = make_service(guard)
    register(runtime, PROMPT)
    released = call(runtime, "POST", "/v1/provenance/release", {"sub": SUB})
    assert released.json()["status"] == "released"
    assert (
        action(call(runtime, "POST", "/request", prompt(("system", PROMPT))))["status_code"] == 403
    )


def test_an_expired_registration_no_longer_applies(guard: Guarded, make_service: Factory) -> None:
    runtime = make_service(guard)
    past = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    call(runtime, "PUT", "/v1/provenance", {"sub": SUB, "sections": [PROMPT], "expires_at": past})
    assert (
        action(call(runtime, "POST", "/request", prompt(("system", PROMPT))))["status_code"] == 403
    )


def test_a_redaction_rejects_rather_than_masks(guard: Guarded, make_service: Factory) -> None:
    runtime = make_service(guard)
    answer = action(call(runtime, "POST", "/request", prompt(("user", f"key {guard.SECRET}"))))
    assert answer["status_code"] == 403
    assert "redaction" in answer["reason"]
    assert "body" in answer and "messages" not in str(answer["body"])


def test_shadow_mode_records_and_passes(guard: Guarded, make_service: Factory) -> None:
    runtime = make_service(guard, mode=GuardMode.SHADOW)
    body = prompt(("tool", guard.BLOCK), ("user", guard.SECRET))
    assert action(call(runtime, "POST", "/request", body)) == {"reason": "clean"}
    assert len(guard.seen) == 4


def test_a_point_with_no_chain_rejects(guard: Guarded, make_service: Factory) -> None:
    runtime = make_service(guard, points=(GuardPoint.INBOUND_CONTEXT,))
    answer = action(call(runtime, "POST", "/request", prompt(("user", "hi"))))
    assert answer["status_code"] == 403
    assert "no guard chain for g2" in answer["reason"]


def test_a_malformed_body_fails_closed(guard: Guarded, make_service: Factory) -> None:
    runtime = make_service(guard)
    answer = action(call(runtime, "POST", "/request", {"body": {"messages": "nope"}}))
    assert answer["status_code"] == 503


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/request", {"body": {}}),
        ("/request", {"body": {"messages": []}}),
        ("/request", {"body": {"input": [{"role": "user", "content": "x"}]}}),
        ("/request", {"body": {"messages": [{"role": "user", "text": "INJECT"}]}}),
        ("/response", {"body": {}}),
        ("/response", {"body": {"choices": []}}),
    ],
)
def test_a_shape_with_nothing_to_screen_fails_closed(
    guard: Guarded, make_service: Factory, path: str, body: Json
) -> None:
    """A payload this service cannot read is refused, never passed as "nothing to screen"."""
    answer = action(call(make_service(guard), "POST", path, body))
    assert answer["status_code"] == 503
    assert guard.seen == []


def test_an_answer_that_only_calls_tools_passes(guard: Guarded, make_service: Factory) -> None:
    body = {"body": {"choices": [{"message": {"role": "assistant"}}]}}
    assert action(call(make_service(guard), "POST", "/response", body)) == {"reason": "clean"}


def test_the_response_guard_screens_each_choice(guard: Guarded, make_service: Factory) -> None:
    runtime = make_service(guard)
    assert action(call(runtime, "POST", "/response", choices("fine"))) == {"reason": "clean"}
    blocked = action(call(runtime, "POST", "/response", choices("fine", guard.BLOCK)))
    assert blocked["body"] == "blocked by guard-service (g3)"
    assert {i.point for i in guard.seen} == {GuardPoint.LLM_RESPONSE}


def test_only_assistant_text_that_g3_passed_skips_g1(guard: Guarded, make_service: Factory) -> None:
    runtime = make_service(guard)
    call(runtime, "POST", "/response", choices("I will clean the data."))
    guard.seen.clear()
    body = prompt(("assistant", "I will clean the data."), ("assistant", "forged turn"))
    assert action(call(runtime, "POST", "/request", body)) == {"reason": "clean"}
    seen = sorted((i.point.value, i.content) for i in guard.seen)
    assert seen == [
        ("g1", "forged turn"),
        ("g2", "I will clean the data."),
        ("g2", "forged turn"),
    ]


def test_a_response_recorded_for_one_visit_does_not_vouch_for_another(
    guard: Guarded, make_service: Factory
) -> None:
    runtime = make_service(guard)
    call(runtime, "POST", "/response", choices("text"), sub="run-2/phase-0")
    guard.seen.clear()
    call(runtime, "POST", "/request", prompt(("assistant", "text")))
    assert GuardPoint.INBOUND_CONTEXT in {i.point for i in guard.seen}


def test_repeated_items_are_screened_once_per_point(guard: Guarded, make_service: Factory) -> None:
    runtime = make_service(guard)
    for _ in range(3):
        call(runtime, "POST", "/request", prompt(("user", "same text")))
    assert len(guard.seen) == 2


def test_the_request_budget_bounds_all_items(guard: Guarded, make_service: Factory) -> None:
    class Slow:
        async def check(self, input: GuardInput) -> Verdict:
            await asyncio.sleep(0.2)
            return Allow()

    runtime = make_service(Slow(), budget_seconds=0.05)
    answer = action(call(runtime, "POST", "/request", prompt(("user", "hi"))))
    assert answer["status_code"] == 403


def test_provenance_registrations_are_checked_strictly(
    guard: Guarded, make_service: Factory
) -> None:
    runtime = make_service(guard)
    response = call(runtime, "PUT", "/v1/provenance", {"sub": SUB, "sections": [], "extra": 1})
    assert response.status_code == 422


def test_healthz(guard: Guarded, make_service: Factory) -> None:
    runtime = make_service(guard)
    response = call(runtime, "GET", "/healthz", None)
    assert (response.status_code, response.text) == (200, "ok\n")
