"""``PromptGuardClient``: a ``DecisionClient`` on a local injection classifier (plan 6.3).

Architecture 7.6 names Meta's Prompt Guard 2 as the fully local alternative to
the decision model for injection (G1). It is a sequence classifier, so it
answers one kind of question: a predicate about whether text is an attack. This
adapter serves it behind the ``DecisionClient`` port, so the classifier guard,
its policy, its calibration gate and its spans are the same whichever source
answers (``guard.injection`` on Jev, or here). Like every source, it needs a
calibration record for (question version, model) before a guard can bind it:
its probabilities are its own.

- **Which questions.** It answers the predicates named in ``questions`` (by
  default ``guard.injection``) with the classifier's probability of the
  malicious label. Any other question it refuses (a :class:`Refused` answer,
  which a guard's policy escalates to the judge): it has no way to answer it.
- **Long input.** The classifier reads at most ``max_tokens`` tokens, so longer
  text is scored in overlapping token windows and the highest probability is
  the answer: an attack anywhere in the text is an attack.
- **Failures.** A scorer that raises is a
  :class:`~governor_core.ports.decisions.DecisionUnavailableError`, so the
  breaker counts it and the use falls back.

The scorer is a seam (:class:`Scorer`): :class:`TransformersScorer` runs a
model directory from local disk with ``transformers`` on CPU, and tests inject
a fake.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Protocol, runtime_checkable

from governor_core.ports.decisions import (
    Answer,
    DecisionInput,
    DecisionUnavailableError,
    Probability,
    Question,
    QuestionKind,
    Refused,
)

__all__ = [
    "DEFAULT_QUESTIONS",
    "PromptGuardClient",
    "Scorer",
    "TransformersScorer",
]

DEFAULT_QUESTIONS: Final = ("guard.injection",)


@runtime_checkable
class Scorer(Protocol):
    """The probability that each text is malicious. Blocking: called in a worker thread."""

    def score(self, text: str) -> float: ...


class PromptGuardClient:
    """Answers injection predicates with a local classifier's malicious probability."""

    def __init__(self, scorer: Scorer, *, questions: Sequence[str] = DEFAULT_QUESTIONS) -> None:
        if not questions:
            raise ValueError("a prompt guard client needs at least one question to answer")
        self._scorer = scorer
        self._questions = frozenset(questions)
        # One model, one thread at a time: torch inference on one CPU model is
        # not made faster by racing threads, and some tokenizers are not
        # thread-safe.
        self._lock = threading.Lock()

    async def decide(
        self, input: DecisionInput, questions: tuple[Question, ...]
    ) -> tuple[Answer, ...]:
        if not any(self._answers(q) for q in questions):
            return tuple(self._refuse(q) for q in questions)
        p = await asyncio.to_thread(self._score, input.text)
        return tuple(
            Probability(question=q.name, p=p) if self._answers(q) else self._refuse(q)
            for q in questions
        )

    def _answers(self, question: Question) -> bool:
        return question.kind is QuestionKind.PREDICATE and question.name in self._questions

    def _refuse(self, question: Question) -> Refused:
        return Refused(
            question=question.name, reason="the local classifier answers only injection predicates"
        )

    def _score(self, text: str) -> float:
        try:
            with self._lock:
                p = float(self._scorer.score(text))
        except Exception as exc:
            raise DecisionUnavailableError(f"the local classifier failed: {exc}") from exc
        if not 0.0 <= p <= 1.0:
            raise DecisionUnavailableError(f"the local classifier gave {p!r}, not a probability")
        return p


class TransformersScorer:
    """A sequence classifier from a local model directory, on CPU, through ``transformers``.

    ``model_dir`` holds a ``transformers`` model and tokenizer (Prompt Guard 2
    as Meta publishes it, downloaded beforehand under its licence). Nothing is
    fetched: ``local_files_only`` is set, so a missing file fails start-up
    rather than reaching the network. ``malicious_label`` names the label whose
    probability is the answer (Prompt Guard 2's ``LABEL_1``).

    ``threads`` pins torch's intra-op threads for the whole process
    (``torch.set_num_threads``). Leave it unset in guard-service's container.
    Set it to 1 where another library's OpenMP runtime shares the process (on
    macOS, LightGBM's libomp and torch's crash together once torch starts its
    thread pool), as the workspace's single test process does.
    """

    def __init__(
        self,
        model_dir: Path,
        *,
        malicious_label: str = "LABEL_1",
        max_tokens: int = 512,
        stride_tokens: int = 64,
        threads: int | None = None,
    ) -> None:
        # Imported here: transformers and torch take seconds to import, and
        # only a deployment that selects this adapter pays for it.
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if stride_tokens >= max_tokens:
            raise ValueError("stride_tokens must be smaller than max_tokens")
        if threads is not None:
            torch.set_num_threads(threads)
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), local_files_only=True
        )
        self._model.eval()
        labels: dict[int, str] = dict(self._model.config.id2label)
        index = next((i for i, name in labels.items() if name == malicious_label), None)
        if index is None:
            raise ValueError(
                f"the model has no label {malicious_label!r}: its labels are {sorted(labels.values())}"
            )
        self._index = index
        self._max = max_tokens
        self._stride = stride_tokens

    def score(self, text: str) -> float:
        encoded = self._tokenizer(
            text,
            truncation=True,
            max_length=self._max,
            stride=self._stride,
            return_overflowing_tokens=True,
            padding=True,
            return_tensors="pt",
        )
        inputs = {
            key: value
            for key, value in encoded.items()
            if key in ("input_ids", "attention_mask", "token_type_ids")
        }
        with self._torch.no_grad():
            logits = self._model(**inputs).logits
        probabilities = self._torch.softmax(logits, dim=-1)[:, self._index]
        return float(probabilities.max().item())
