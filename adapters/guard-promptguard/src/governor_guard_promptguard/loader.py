"""Entry point ``governor.decisions`` = ``promptguard``: a local injection classifier.

As with ``decisions-api`` and ``llm-judge``, the client comes wrapped in a
circuit breaker that counts
:class:`~governor_core.ports.decisions.DecisionUnavailableError`, and the
caller adds the ``Monitoring`` decorator. A model directory that is missing or
unreadable stops start-up.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt

from governor_core.decorators import CircuitBreaker, counts_as_decision_failure, decorate
from governor_core.errors import ConfigurationError
from governor_core.ports.decisions import DECISIONS_PORT, DecisionClient
from governor_core.registry import AdapterOptions, parse_options
from governor_guard_promptguard.client import (
    DEFAULT_QUESTIONS,
    PromptGuardClient,
    TransformersScorer,
)

__all__ = ["PromptGuardOptions", "load"]


class PromptGuardOptions(BaseModel):
    """``model_dir`` is a local ``transformers`` model directory; nothing is downloaded."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_dir: str = Field(min_length=1)
    model: str = Field(default="prompt-guard-2-86m", min_length=1)
    """The model's exact id, as its calibration records name it."""
    questions: tuple[str, ...] = Field(default=DEFAULT_QUESTIONS, min_length=1)
    """The predicate questions it answers (it refuses every other)."""
    malicious_label: str = Field(default="LABEL_1", min_length=1)
    max_tokens: PositiveInt = 512
    stride_tokens: int = Field(default=64, ge=0)
    threads: PositiveInt | None = None
    """torch's intra-op threads for the process; unset leaves torch's default."""
    max_pending: PositiveInt = 16
    """Calls that may wait for the classifier; one more fails at once as unavailable."""
    breaker_failures: PositiveInt = 5
    breaker_reset_seconds: PositiveFloat = 30.0


def load(options: AdapterOptions) -> DecisionClient:
    parsed = parse_options(PromptGuardOptions, options)
    model_dir = Path(parsed.model_dir)
    if not model_dir.is_dir():
        raise ConfigurationError(f"no local classifier model at {model_dir}")
    try:
        scorer = TransformersScorer(
            model_dir,
            malicious_label=parsed.malicious_label,
            max_tokens=parsed.max_tokens,
            stride_tokens=parsed.stride_tokens,
            threads=parsed.threads,
        )
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"cannot load the classifier in {model_dir}: {exc}") from exc
    breaker = CircuitBreaker(
        failure_threshold=parsed.breaker_failures,
        reset_after=parsed.breaker_reset_seconds,
        is_failure=counts_as_decision_failure,
    )
    client = PromptGuardClient(scorer, questions=parsed.questions, max_pending=parsed.max_pending)
    return decorate(client, breaker, port=DECISIONS_PORT.name)
