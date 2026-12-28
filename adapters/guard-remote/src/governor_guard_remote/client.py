"""The client: one ``POST /v1/screen`` per check, the answer read as the verdict.

guard-service runs the point's chain and answers with the verdict it acted
on (``governor_core.guard_screen``). Anything else is a failure, never a
verdict: a transport error, a status other than 200, a body that does not
parse or that holds the wrong number of verdicts all raise
:class:`GuardServiceUnavailableError`, so the caller fails closed (a guard
port has no "off" mode). The client never retries: the caller decides
whether to ask again (memory-service's outbox does).
"""

from __future__ import annotations

import httpx2
from pydantic import ValidationError

from governor_core.guard_screen import SCREEN_PATH, ScreenRequest, ScreenResponse
from governor_core.ports.guard import GuardInput, Verdict

__all__ = ["GuardServiceUnavailableError", "RemoteGuard"]


class GuardServiceUnavailableError(RuntimeError):
    """guard-service gave no verdict. Callers treat it as a failed guard: fail closed."""


class RemoteGuard:
    """A :class:`~governor_core.ports.guard.Guard` over guard-service's screening API.

    ``client`` carries the base URL, TLS settings and timeout; the loader
    builds it. Only G5 and G6 can be asked (``SCREENED_POINTS``): a check at
    another point raises before anything is sent.
    """

    def __init__(self, client: httpx2.AsyncClient) -> None:
        self._client = client

    async def check(self, input: GuardInput) -> Verdict:
        try:
            body = ScreenRequest(point=input.point, sub=input.sub, items=(input.content,))
        except ValidationError as exc:
            raise GuardServiceUnavailableError(
                f"guard-service does not screen {input.point.value} for callers"
            ) from exc
        try:
            response = await self._client.post(
                SCREEN_PATH,
                content=body.model_dump_json(),
                headers={"content-type": "application/json"},
            )
        except httpx2.HTTPError as exc:
            raise GuardServiceUnavailableError(
                f"guard-service is unreachable: {type(exc).__name__}"
            ) from exc
        if response.status_code != 200:
            raise GuardServiceUnavailableError(
                f"guard-service answered HTTP {response.status_code}"
            )
        try:
            answer = ScreenResponse.model_validate_json(response.content)
        except ValidationError as exc:
            raise GuardServiceUnavailableError("guard-service's answer did not parse") from exc
        if len(answer.verdicts) != 1:
            raise GuardServiceUnavailableError(
                f"guard-service gave {len(answer.verdicts)} verdicts for one item"
            )
        return answer.verdicts[0]

    async def aclose(self) -> None:
        """Close the HTTP pool; the composition root calls it at shutdown."""
        await self._client.aclose()
