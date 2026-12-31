"""Decision callers' tokens, each kept current in a file (plan 6.4).

guard-service (the classifier guards of plan 6.3) and memory-service (triage,
plan 5.6) ask decision models such as Jev through gateway listeners that
serve the LLM routes, which from 3.3 refuse any call without a token the
engine signed for the ``llm-gateway`` audience whose ``models`` claim names
the model (record 0024). Only the engine holds signing keys, so the engine
mints each caller's tokens and writes the current one to a file on a volume
only it and that caller mount (the caller read-only), one writer per caller.
The ``decisions-api`` adapter reads that file afresh for every call
(``token_file``).

A token keys its own model-call bucket at the gateway by its ``jti`` (a
non-phase token, record 0024 item 3), so the writer replaces it every
``rotate_seconds``, well inside both the token's lifetime and the bucket's
size at guard-service's rate. A token names only the models it is for, and
the MCP listener refuses it (wrong audience), so it reaches no tool.

The file is replaced atomically (written beside it, then renamed), so a
reader sees the old token or the new one, never half of one.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from collections.abc import Awaitable, Callable, Sequence
from datetime import timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from governor_core.engine.tokens import DECISION_AUDIENCE, decision_caller_sub
from governor_core.ports.credentials import CredentialIssuer, TokenRequest
from governor_core.types.ids import RUN_ID_PATTERN

__all__ = [
    "DECISION_CALLER_ROLE",
    "DecisionTokenSettings",
    "DecisionTokenWriter",
    "check_distinct_callers",
]

_log = logging.getLogger(__name__)

DECISION_CALLER_ROLE = "decisions"
"""The role a decision caller's token names. No compiled policy grants it a tool."""


class DecisionTokenSettings(BaseModel):
    """One decision caller's token file (``GOVERNOR_DECISION_TOKENS``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str = Field(min_length=1)
    """Where the current token is written, on a volume the caller mounts read-only."""
    caller: str = Field(default="guard-service", pattern=RUN_ID_PATTERN)
    """Names the caller in the token (``sub`` is ``<caller>/decisions``)."""
    models: tuple[str, ...] = Field(min_length=1)
    """The exact model ids the caller may ask (its decision sources)."""
    ttl_seconds: PositiveInt = 120
    rotate_seconds: PositiveInt = 20

    @model_validator(mode="after")
    def _rotates_in_time(self) -> DecisionTokenSettings:
        if self.rotate_seconds * 2 > self.ttl_seconds:
            raise ValueError(
                "rotate_seconds must be at most half of ttl_seconds, so a token read "
                "just before rotation still has time to be used"
            )
        return self


def check_distinct_callers(callers: Sequence[DecisionTokenSettings]) -> None:
    """Raise ``ValueError`` unless every caller and every token path appears once.

    Two writers on one file would overwrite each other's tokens, and one
    caller with two files would hold two buckets at the gateway.
    """
    for what, values in (
        ("caller", [c.caller for c in callers]),
        ("path", [os.path.normpath(c.path) for c in callers]),
    ):
        repeated = sorted({v for v in values if values.count(v) > 1})
        if repeated:
            raise ValueError(f"each decision token {what} may appear once: {repeated}")


class DecisionTokenWriter:
    """Mints a decision caller's token and keeps the newest one in its file."""

    def __init__(
        self,
        issuer: CredentialIssuer,
        settings: DecisionTokenSettings,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._issuer = issuer
        self._settings = settings
        self._sleep = sleep
        self._path = Path(settings.path)

    async def write_once(self) -> None:
        """Mint one token and replace the file with it."""
        s = self._settings
        issued = await self._issuer.mint(
            TokenRequest(
                run_id=s.caller,
                sub=decision_caller_sub(s.caller),
                role=DECISION_CALLER_ROLE,
                audience=DECISION_AUDIENCE,
                ttl=timedelta(seconds=s.ttl_seconds),
                models=frozenset(s.models),
            )
        )
        await asyncio.to_thread(self._replace, issued.token.get_secret_value())

    def _replace(self, token: str) -> None:
        staged = self._path.with_name(f".{self._path.name}.new")
        fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(token)
        os.replace(staged, self._path)

    async def run(self) -> None:
        """Write a token now and every ``rotate_seconds`` until cancelled.

        A failed write is logged and tried again at the next rotation. Once
        the old token expires the gateway refuses it (HTTP 401), which the
        caller's ``decisions-api`` client treats as the dependency being
        unavailable: its fallback chain, then its use's fail mode, decide.
        """
        while True:
            try:
                await self.write_once()
            except Exception:
                _log.exception("Could not write the decision token at %s", self._path)
            await self._sleep(self._settings.rotate_seconds)

    def start(self) -> Callable[[], Awaitable[None]]:
        """Run :meth:`run` as a task; returns the coroutine function that stops it."""
        task = asyncio.get_running_loop().create_task(self.run())

        async def stop() -> None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        return stop
