"""The example domain's typed configuration.

- :class:`ExampleConfig` is the lifecycle's ``domain_config`` block, which
  the core keeps opaque (architecture 7.8).
- :class:`LaunchOptions` are the run's launch options, which the engine
  passes to the ``notes`` server as it starts (``RunRequest.launch_options``,
  as ds-tools gets its dataset location).
- :class:`ResearchOptions` are the launch options of the ``library`` server
  (plan 8.2, research-domain spec section 3): the corpus, the question and
  the answer key, which no tool returns.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from governor_example.corpus import CORPUS_PATTERN, KeyPoint

__all__ = ["ExampleConfig", "Fact", "LaunchOptions", "ResearchOptions"]

type Fact = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class ExampleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    target_score: float = Field(gt=0, le=1)
    """The draft score a Write visit must reach to finish with ``success``."""


class LaunchOptions(BaseModel):
    """The run's subject: a topic and the facts a draft about it should state.

    An empty fact list is allowed here so that the engine policy, not the
    server's start-up, refuses it (``preflight`` halts with ``no_facts``).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    topic: str = Field(min_length=1, max_length=200)
    facts: tuple[Fact, ...] = Field(default=(), max_length=100)


class ResearchOptions(BaseModel):
    """One research run: a corpus, a question, and the key points a complete answer makes.

    ``key_points`` is the answer key: the server scores against it and never
    returns it. An empty question is allowed here so that the engine policy,
    not the server's start-up, refuses it (``preflight`` halts with
    ``no_question``, plan 8.3).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    corpus: str = Field(pattern=CORPUS_PATTERN)
    question: str = Field(default="", max_length=1000)
    key_points: tuple[KeyPoint, ...] = Field(default=(), max_length=50)
