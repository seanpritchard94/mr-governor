"""The question catalog: decision-model questions as versioned data (architecture 7.3, plan 5.3).

A question has a name, a kind, instructions, its choices or levels, and a
version (:class:`~governor_core.ports.decisions.Question`). Questions are
reviewed like prompts, so they live in YAML files beside the code that asks
them, not in code:

- the core's generic questions (the transition check, memory triage) are
  ``core.yaml`` in this package, :func:`core_question_catalog`;
- a domain's own questions are in its pack, named ``<domain>.<question>``,
  and the pack returns them from ``DomainPack.questions()``.

**A version's content is fixed.** Thresholds are calibrated per (question
version, model) pair (plan 5.4), so a change to a question's kind,
instructions or options needs a new version, or the old calibration would
silently apply to a different question. Each entry in a file carries the
:func:`question_digest` of its content, and loading fails if the content no
longer matches it. Changing a published version therefore also changes its
digest line, which a reviewer sees; the normal change is to add a new version
and keep the old one, so calibration records that name it still resolve.

A name belongs to one catalog: :meth:`QuestionCatalog.merge` refuses a name
that two catalogs both define, so a domain cannot shadow a core question.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable
from importlib.resources import files
from pathlib import Path
from typing import Self

import yaml
from pydantic import Field, PositiveInt, field_validator, model_validator

from governor_core.lifecycle.loader import StrictYamlLoader
from governor_core.ports.decisions import Question, QuestionKind
from governor_core.types.base import FrozenModel

__all__ = [
    "QuestionCatalog",
    "QuestionCatalogError",
    "QuestionEntry",
    "QuestionFile",
    "UnknownQuestionError",
    "core_question_catalog",
    "load_question_catalog",
    "parse_question_catalog",
    "question_digest",
]

_REF = re.compile(r"^(?P<name>[a-z][a-z0-9_.-]*)@v(?P<version>[1-9][0-9]*)$")


class QuestionCatalogError(ValueError):
    """A catalog file is unreadable, or its questions break a catalog rule."""


class UnknownQuestionError(LookupError):
    def __init__(self, ref: str, known: list[str]) -> None:
        self.ref = ref
        self.known = known
        super().__init__(ref)

    def __str__(self) -> str:
        return f"unknown question {self.ref!r}; the catalog has {self.known}"


def question_digest(question: Question) -> str:
    """``sha256:<hex>`` over what the model is asked: kind, instructions and options.

    The name and version are left out, so the digest says only whether two
    versions ask the same thing.
    """
    content = {
        "kind": question.kind.value,
        "instructions": question.instructions,
        "options": list(question.options),
    }
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class QuestionEntry(FrozenModel):
    """One question version as a catalog file writes it, with its digest."""

    name: str
    version: PositiveInt
    kind: QuestionKind
    instructions: str
    options: tuple[str, ...] = ()
    digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    @field_validator("instructions")
    @classmethod
    def _strip(cls, value: str) -> str:
        # YAML block scalars end in a newline; it is not part of the question.
        return value.strip()

    def question(self) -> Question:
        return Question(
            name=self.name,
            version=self.version,
            kind=self.kind,
            instructions=self.instructions,
            options=self.options,
        )

    @model_validator(mode="after")
    def _digest_matches(self) -> Self:
        actual = question_digest(self.question())
        if actual != self.digest:
            raise ValueError(
                f"{self.name}@v{self.version}: its content does not match its digest "
                f"(the content's digest is {actual}). A published version's content is "
                "fixed: add a new version instead, or, if this version has never been "
                "calibrated or shipped, update its digest"
            )
        return self


class QuestionFile(FrozenModel):
    """A catalog file: ``questions``, a list of :class:`QuestionEntry`."""

    questions: tuple[QuestionEntry, ...] = ()


class QuestionCatalog(FrozenModel):
    """Every version of every question one owner (the core, or one domain) defines.

    Lookups fail loudly rather than guess a version.
    """

    questions: tuple[Question, ...] = ()

    @model_validator(mode="after")
    def _unique_refs(self) -> Self:
        counts = Counter(q.ref for q in self.questions)
        repeated = sorted(ref for ref, n in counts.items() if n > 1)
        if repeated:
            raise ValueError(f"question versions repeat in the catalog: {repeated}")
        return self

    def names(self) -> list[str]:
        """Each question name once, in file order."""
        return list(dict.fromkeys(q.name for q in self.questions))

    def refs(self) -> list[str]:
        return [q.ref for q in self.questions]

    def versions(self, name: str) -> list[int]:
        return sorted(q.version for q in self.questions if q.name == name)

    def get(self, name: str, version: int) -> Question:
        """The exact version. Raises :class:`UnknownQuestionError` if the catalog lacks it."""
        # A scan, not a cached index: ``model_copy`` would carry a stale one.
        found = next((q for q in self.questions if q.name == name and q.version == version), None)
        if found is None:
            raise UnknownQuestionError(f"{name}@v{version}", self.refs())
        return found

    def latest(self, name: str) -> Question:
        """The highest version of ``name``."""
        versions = self.versions(name)
        if not versions:
            raise UnknownQuestionError(name, self.refs())
        return self.get(name, versions[-1])

    def resolve(self, ref: str) -> Question:
        """A question by its ``name@v<version>`` reference, as spans and calibration records name it."""
        match = _REF.fullmatch(ref)
        if match is None:
            raise UnknownQuestionError(ref, self.refs())
        return self.get(match["name"], int(match["version"]))

    def merge(self, *others: QuestionCatalog) -> QuestionCatalog:
        """One catalog from several owners'. A name two of them define is an error."""
        owners: dict[str, int] = {}
        clashes: set[str] = set()
        catalogs = (self, *others)
        for index, catalog in enumerate(catalogs):
            for name in catalog.names():
                if owners.setdefault(name, index) != index:
                    clashes.add(name)
        if clashes:
            raise QuestionCatalogError(
                f"questions defined by more than one catalog: {sorted(clashes)}"
            )
        return QuestionCatalog(questions=tuple(q for c in catalogs for q in c.questions))


def _check_namespace(questions: Iterable[Question], namespace: str) -> None:
    prefix = f"{namespace}."
    outside = sorted({q.name for q in questions if not q.name.startswith(prefix)})
    if outside:
        raise QuestionCatalogError(
            f"questions of {namespace!r} must be named {prefix}<question>: {outside}"
        )


def parse_question_catalog(text: str, *, namespace: str | None = None) -> QuestionCatalog:
    """Parse a catalog file. Repeated keys are an error, as in a lifecycle file.

    With ``namespace`` (a domain's name), every question must be named
    ``<namespace>.<question>``. Raises :class:`QuestionCatalogError` for
    unreadable YAML or a broken namespace, and pydantic's ``ValidationError``
    (also a ``ValueError``) for an invalid entry or a repeated version.
    """
    try:
        raw = yaml.load(text, Loader=StrictYamlLoader)  # a SafeLoader subclass
    except yaml.YAMLError as exc:
        raise QuestionCatalogError(f"the question catalog is not valid YAML: {exc}") from exc
    entries = QuestionFile.model_validate(raw if raw is not None else {})
    questions = tuple(entry.question() for entry in entries.questions)
    if namespace is not None:
        _check_namespace(questions, namespace)
    return QuestionCatalog(questions=questions)


def load_question_catalog(path: Path, *, namespace: str | None = None) -> QuestionCatalog:
    """Read a catalog file, such as a domain pack's ``questions.yaml``."""
    return parse_question_catalog(path.read_text(encoding="utf-8"), namespace=namespace)


@functools.cache
def core_question_catalog() -> QuestionCatalog:
    """The core's generic questions (``core.yaml``)."""
    text = files(__package__).joinpath("core.yaml").read_text(encoding="utf-8")
    return parse_question_catalog(text)
