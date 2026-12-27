"""The example domain's typed configuration.

- :class:`ExampleConfig` is the lifecycle's ``domain_config`` block, which
  the core keeps opaque (architecture 7.8).
- :class:`LaunchOptions` are the run's launch options, which the engine
  passes to the ``notes`` server as it starts (``RunRequest.launch_options``,
  as ds-tools gets its dataset location).
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

__all__ = ["ExampleConfig", "Fact", "LaunchOptions"]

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
