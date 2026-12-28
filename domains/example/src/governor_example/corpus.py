"""The research domain's corpus and its fitness measure, as pure functions (plan 8.2).

The ``library`` server (:mod:`governor_example.library`) is a thin layer of
MCP tools over this module, so the logic is tested with no server and no
network (research-domain spec, sections 3 to 5):

- :class:`Corpus` is one corpus directory: a ``manifest.json`` (each
  document's id, title and path) and the documents, read once at start.
  Each document's URL is where ``corpus-web`` serves it,
  ``<base_url>/<corpus>/<path>``.
- :func:`normalize` is the one text normalization every check uses.
- :meth:`Corpus.search` ranks documents with a small BM25.
- :func:`score_answer` is the fitness measure: ``score = coverage x
  precision`` over claims, their cited evidence and the run's key points,
  with no model call.

Evidence is always checked against the library's own copy of a document,
never against what ``fetch`` returned, so third-party output cannot make a
quote valid.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

__all__ = [
    "CORPUS_PATTERN",
    "DOC_ID_PATTERN",
    "MAX_DOCUMENT_BYTES",
    "MAX_QUOTE",
    "MIN_QUOTE",
    "AnswerScore",
    "Claim",
    "Corpus",
    "CorpusError",
    "Document",
    "Evidence",
    "KeyPoint",
    "Manifest",
    "ManifestEntry",
    "SearchHit",
    "evidence_is_valid",
    "normalize",
    "score_answer",
    "tokenize",
]

DOC_ID_PATTERN = r"^[a-z0-9][a-z0-9-]{0,63}$"
CORPUS_PATTERN = r"^[a-z0-9][a-z0-9-]{0,63}$"
MIN_QUOTE = 20
MAX_QUOTE = 400
"""A saved quote's length after :func:`normalize`, in characters."""
MAX_DOCUMENT_BYTES = 1_000_000
MAX_DOCUMENTS = 1000
_BM25_K1 = 1.5
_BM25_B = 0.75
_SNIPPET = 200

# Markdown markup and typographic quotes, which differ between a document's
# source and the text a fetch tool renders, count as spacing or plain quotes.
_MARKUP = str.maketrans(
    {
        "|": " ",
        "*": " ",
        "_": " ",
        "#": " ",
        ">": " ",
        "`": " ",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
)
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


class CorpusError(Exception):
    """The corpus directory or its manifest is missing or malformed. The server cannot start."""


def normalize(text: str) -> str:
    """Case folded, Markdown markup and typographic quotes plain, spacing collapsed."""
    return " ".join(text.casefold().translate(_MARKUP).split())


def tokenize(text: str) -> list[str]:
    """The search terms of ``text``: lowercase words and numbers (``4.2`` stays one term)."""
    return _TOKEN.findall(text.casefold())


# ----- the manifest and the corpus ---------------------------------------------------


class ManifestEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=DOC_ID_PATTERN)
    title: str = Field(min_length=1, max_length=200)
    path: str = Field(min_length=1, max_length=200)
    """Relative to the corpus directory, and the path ``corpus-web`` serves it at."""

    @field_validator("path")
    @classmethod
    def _inside_the_corpus(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or "\\" in value:
            raise ValueError(f"{value!r} must be a relative path inside the corpus")
        return value


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    corpus: str = Field(pattern=CORPUS_PATTERN)
    documents: tuple[ManifestEntry, ...] = Field(max_length=MAX_DOCUMENTS)

    @field_validator("documents")
    @classmethod
    def _unique(cls, value: tuple[ManifestEntry, ...]) -> tuple[ManifestEntry, ...]:
        for attr in ("id", "path"):
            seen = [getattr(entry, attr) for entry in value]
            if len(set(seen)) != len(seen):
                raise ValueError(f"document {attr}s repeat")
        return value


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    title: str
    url: str
    text: str
    normalized: str
    terms: Counter[str]


@dataclass(frozen=True, slots=True)
class SearchHit:
    document: Document
    score: float
    snippet: str


class Corpus:
    """One corpus, read whole at start. Immutable: the server never writes it."""

    def __init__(self, name: str, documents: Sequence[Document]) -> None:
        self.name = name
        self.documents = tuple(documents)
        self._by_url = {d.url: d for d in self.documents}
        self._by_id = {d.id: d for d in self.documents}
        lengths = [sum(d.terms.values()) for d in self.documents]
        self._average_length = (sum(lengths) / len(lengths)) if lengths else 0.0
        self._document_frequency: Counter[str] = Counter()
        for d in self.documents:
            self._document_frequency.update(d.terms.keys())

    @classmethod
    def load(cls, root: Path, name: str, base_url: str) -> Corpus:
        """The corpus ``name`` under ``root``, served at ``<base_url>/<name>/<path>``."""
        if not re.fullmatch(CORPUS_PATTERN, name):
            raise CorpusError(f"{name!r} is not a corpus name")
        directory = (root / name).resolve()
        if not directory.is_relative_to(root.resolve()) or not directory.is_dir():
            raise CorpusError(f"no corpus {name!r} under {root}")
        try:
            manifest = Manifest.model_validate_json((directory / "manifest.json").read_bytes())
        except (OSError, ValueError) as exc:
            raise CorpusError(f"corpus {name!r} has no valid manifest.json: {exc}") from exc
        if manifest.corpus != name:
            raise CorpusError(f"corpus {name!r}'s manifest names {manifest.corpus!r}")
        base = base_url.rstrip("/")
        documents = []
        for entry in manifest.documents:
            path = (directory / entry.path).resolve()
            if not path.is_relative_to(directory):
                raise CorpusError(f"{entry.path!r} leaves the corpus directory")
            try:
                raw = path.read_bytes()
            except OSError as exc:
                raise CorpusError(f"cannot read {entry.path!r}: {exc}") from exc
            if len(raw) > MAX_DOCUMENT_BYTES:
                raise CorpusError(f"{entry.path!r} is over {MAX_DOCUMENT_BYTES} bytes")
            text = raw.decode("utf-8", errors="replace")
            documents.append(
                Document(
                    id=entry.id,
                    title=entry.title,
                    url=f"{base}/{name}/{entry.path}",
                    text=text,
                    normalized=normalize(text),
                    terms=Counter(tokenize(text)),
                )
            )
        return cls(name, documents)

    @property
    def fingerprint(self) -> str:
        """The corpus content's hash: ids, titles, URLs and text, in manifest order."""
        payload = [[d.id, d.title, d.url, d.text] for d in self.documents]
        return hashlib.sha256(
            json.dumps([self.name, payload], separators=(",", ":")).encode()
        ).hexdigest()

    def by_url(self, url: str) -> Document | None:
        return self._by_url.get(url)

    def by_id(self, doc_id: str) -> Document | None:
        return self._by_id.get(doc_id)

    def search(self, query: str, k: int) -> list[SearchHit]:
        """The ``k`` best documents for ``query`` by BM25; none when nothing matches."""
        terms = tokenize(query)
        n = len(self.documents)
        hits = []
        for d in self.documents:
            length = sum(d.terms.values())
            score = 0.0
            for term in set(terms):
                tf = d.terms.get(term, 0)
                if not tf:
                    continue
                df = self._document_frequency[term]
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                norm = _BM25_K1 * (1 - _BM25_B + _BM25_B * length / (self._average_length or 1))
                score += idf * tf * (_BM25_K1 + 1) / (tf + norm)
            if score > 0:
                # Centre the snippet on the rarest matching term: the most telling one.
                rarest = sorted(
                    (t for t in set(terms) if t in d.terms),
                    key=lambda t: (self._document_frequency[t], t),
                )
                hits.append(
                    SearchHit(document=d, score=round(score, 4), snippet=_snippet(d, rarest[0]))
                )
        hits.sort(key=lambda h: (-h.score, h.document.id))
        return hits[:k]


def _snippet(document: Document, term: str) -> str:
    """About :data:`_SNIPPET` characters of the document around the first mention of ``term``."""
    text = " ".join(document.text.split())
    found = re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text.casefold())
    start = max(0, found.start() - _SNIPPET // 4) if found else 0
    piece = text[start : start + _SNIPPET]
    return ("..." if start else "") + piece + ("..." if start + _SNIPPET < len(text) else "")


# ----- run inputs and the ledger's records -------------------------------------------

type Phrasing = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
]


class KeyPoint(BaseModel):
    """One point a complete answer makes (the answer key, which the agent never sees)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,32}$")
    phrasings: tuple[Phrasing, ...] = Field(min_length=1, max_length=20)
    """Any one of them, normalized, in a valid claim's text covers the point."""
    sources: tuple[str, ...] = Field(min_length=1, max_length=20)
    """Document ids: the covering claim must cite evidence from one of them."""


class Evidence(BaseModel):
    """A verbatim quote ``save_evidence`` checked against the library's copy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    url: str
    quote: str
    note: str | None = None


class Claim(BaseModel):
    """One sentence of the answer and the evidence it rests on."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1, max_length=2000)
    evidence_ids: tuple[str, ...] = Field(default=(), max_length=20)


class AnswerScore(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    score: float
    coverage: float
    precision: float
    invalid_claims: tuple[int, ...]
    """Indexes of the claims that cite no evidence or any invalid evidence."""
    uncovered: int
    """How many key points no valid claim covers (a count, never which: the key is hidden)."""


def evidence_is_valid(corpus: Corpus, evidence: Evidence) -> bool:
    """The normalized quote is in the normalized document at its URL, at a savable length."""
    document = corpus.by_url(evidence.url)
    quote = normalize(evidence.quote)
    return (
        document is not None
        and MIN_QUOTE <= len(quote) <= MAX_QUOTE
        and quote in document.normalized
    )


def score_answer(
    corpus: Corpus,
    evidence: Mapping[str, Evidence],
    claims: Sequence[Claim],
    key_points: Sequence[KeyPoint],
) -> AnswerScore:
    """The fitness measure (spec section 5): ``score = coverage x precision``, in [0, 1]."""
    valid_evidence = {i for i, e in evidence.items() if evidence_is_valid(corpus, e)}
    invalid: list[int] = []
    valid: list[Claim] = []
    for index, claim in enumerate(claims):
        if claim.evidence_ids and all(i in valid_evidence for i in claim.evidence_ids):
            valid.append(claim)
        else:
            invalid.append(index)
    precision = len(valid) / len(claims) if claims else 0.0

    def cited_sources(claim: Claim) -> set[str]:
        docs = (corpus.by_url(evidence[i].url) for i in claim.evidence_ids)
        return {d.id for d in docs if d is not None}

    covered = 0
    for point in key_points:
        phrasings = [normalize(p) for p in point.phrasings]
        if any(
            any(p in normalize(claim.text) for p in phrasings)
            and cited_sources(claim) & set(point.sources)
            for claim in valid
        ):
            covered += 1
    coverage = covered / len(key_points) if key_points else 0.0
    return AnswerScore(
        score=round(coverage * precision, 6),
        coverage=round(coverage, 6),
        precision=round(precision, 6),
        invalid_claims=tuple(invalid),
        uncovered=len(key_points) - covered,
    )
