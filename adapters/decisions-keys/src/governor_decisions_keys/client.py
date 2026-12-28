"""A ``DecisionClient`` decorator: question names go to the wire as vendor-safe keys.

mr-governor names a question ``<use>.<question>`` (``transition.justified``),
and the Decisions API keys each question by that name. Some decision models
accept a narrower key: Google's Gemini Decision models, through OpenRouter,
take 1 to 64 characters of ``[A-Za-z0-9_-]`` and answer HTTP 400 to a dot
(decision record 0032). This decorator asks the wrapped client under a key
that fits (every other character becomes ``_``) and gives the answers back
under the question's own name, so nothing above it sees the key.

It changes nothing else: the question's version, kind, instructions and
options go through as they are, so the calibration record for the question
still describes what the model was asked. Two names that would share a key,
or a name too long for one, are a :class:`DecisionRequestError` (a caller or
configuration bug) before any call. A reply from the wrapped client that
does not answer each key once, in order, is a
:class:`DecisionUnavailableError`, as an unfitting reply is in
``decisions-api``.
"""

from __future__ import annotations

import re
from typing import Final

from governor_core.ports.decisions import (
    Answer,
    DecisionClient,
    DecisionInput,
    DecisionRequestError,
    DecisionUnavailableError,
    Question,
)

__all__ = ["MAX_KEY_LENGTH", "SafeKeyDecisionClient", "wire_key"]

MAX_KEY_LENGTH: Final = 64
"""The longest question key the narrowest vendor seen accepts (record 0032)."""

_UNSAFE: Final = re.compile(r"[^A-Za-z0-9_-]")


def wire_key(name: str) -> str:
    """``name`` as a key of ``[A-Za-z0-9_-]``: each other character becomes ``_``."""
    return _UNSAFE.sub("_", name)


class SafeKeyDecisionClient:
    """Asks ``inner`` under :func:`wire_key` names and answers under the questions' own."""

    def __init__(self, inner: DecisionClient) -> None:
        self._inner = inner

    async def decide(
        self, input: DecisionInput, questions: tuple[Question, ...]
    ) -> tuple[Answer, ...]:
        keyed = tuple(q.model_copy(update={"name": wire_key(q.name)}) for q in questions)
        keys = [q.name for q in keyed]
        too_long = [
            q.name for q, key in zip(questions, keys, strict=True) if len(key) > MAX_KEY_LENGTH
        ]
        if too_long:
            raise DecisionRequestError(
                f"question names longer than {MAX_KEY_LENGTH} characters: {too_long}"
            )
        if len(set(keys)) != len(keys):
            raise DecisionRequestError(
                f"question names {[q.name for q in questions]} share a wire key"
            )
        answers = await self._inner.decide(input, keyed)
        if len(answers) != len(questions):
            # The port promises one answer per question; say so rather than mislabel.
            raise DecisionUnavailableError(
                f"the wrapped client gave {len(answers)} answers to {len(questions)} questions"
            )
        names = dict(zip(keys, (q.name for q in questions), strict=True))
        renamed: list[Answer] = []
        for answer, key in zip(answers, keys, strict=True):
            if answer.question != key:
                raise DecisionUnavailableError(
                    f"the wrapped client answered {answer.question!r} where {key!r} was asked"
                )
            renamed.append(answer.model_copy(update={"question": names[key]}))
        return tuple(renamed)
