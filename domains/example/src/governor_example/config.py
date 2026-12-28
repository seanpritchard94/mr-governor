"""The example domain's typed configuration.

- :class:`ExampleConfig` is the lifecycle's ``domain_config`` block, which
  the core keeps opaque (architecture 7.8).
- :class:`ResearchOptions` are the run's launch options, which the engine
  passes to the ``library`` server as it starts (``RunRequest.launch_options``,
  research-domain spec section 3): the corpus, the question and the answer
  key, which no tool returns.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from governor_example.corpus import CORPUS_PATTERN, KeyPoint

__all__ = ["ExampleConfig", "ResearchOptions"]


class ExampleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    target_score: float = Field(default=0.8, gt=0, le=1)
    """The answer score a Review visit must reach to finish with ``success``."""


class ResearchOptions(BaseModel):
    """One research run: a corpus, a question, and the key points a complete answer makes.

    ``key_points`` is the answer key: the server scores against it and never
    returns it. An empty question or key is allowed here so that the engine
    policy, not the server's start-up, refuses it (``preflight`` halts with
    ``no_question`` or ``no_key_points``, plan 8.3).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    corpus: str = Field(pattern=CORPUS_PATTERN)
    question: str = Field(default="", max_length=1000)
    key_points: tuple[KeyPoint, ...] = Field(default=(), max_length=50)
