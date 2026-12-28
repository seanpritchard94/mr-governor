"""``PresidioGuard``: find personal data with Presidio and replace it by its entity type.

memory-service runs it on every write, before the item is stored (G5's first
step, architecture 7.5 and 7.6). It enforces from the start, unlike the other
guards, which start in shadow mode, because stored memories are replayed
into later runs. The guard never blocks: content with personal data gets a
``Redact`` verdict whose content has each finding replaced by its entity
type in angle brackets (``<EMAIL_ADDRESS>``); content without any gets
``Allow``.

- **Entities.** :data:`DEFAULT_ENTITIES` are the identifiers of a person
  that Presidio's English recognizers find. Organizations, dates, places,
  nationalities and URLs are left out by default: on their own they rarely
  identify anyone, and in what a data-science run learns ("the ``city``
  column has 40% nulls", "LightGBM beat CatBoost") they are mostly column
  names and library names, so redacting them would ruin the memory. A
  deployment can choose its own list.
- **Offline.** The spaCy model is installed as a package, and Presidio's
  e-mail check reads the public suffix list that ``tldextract`` ships,
  rather than fetching it (``TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS`` is set
  empty unless the environment sets it), so the guard never reaches the
  network.
- **Replacement is done here**, from the analyzer's spans
  (:func:`replace_spans`), not by ``presidio-anonymizer``, whose release
  pins ``cryptography`` below the version the workspace's identity adapter
  needs (one lockfile). Overlapping findings merge into one span, named
  after the finding with the higher score.
- **Vendor types stay here.** Presidio's engines and results never leave
  this module; callers see only the core's verdicts.

Presidio's engines are synchronous and spaCy's pipeline is not documented
as thread-safe, so each check runs in a worker thread under one lock.
"""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from governor_core.ports.guard import Allow, GuardInput, Redact, Verdict

__all__ = ["DEFAULT_ENTITIES", "Finding", "PresidioGuard", "PresidioSettings", "replace_spans"]

DEFAULT_ENTITIES: tuple[str, ...] = (
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "IBAN_CODE",
    "IP_ADDRESS",
    "MAC_ADDRESS",
    "CRYPTO",
    "US_SSN",
    "US_ITIN",
    "US_PASSPORT",
    "US_DRIVER_LICENSE",
    "US_BANK_NUMBER",
    "UK_NHS",
    "MEDICAL_LICENSE",
)
"""Presidio entity types that identify a person, redacted by default."""

_SUFFIX_LIST_URLS = "TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS"


@dataclass(frozen=True, slots=True)
class Finding:
    """One span of personal data: ``text[start:end]`` is an ``entity``."""

    start: int
    end: int
    entity: str
    score: float


def replace_spans(text: str, findings: Iterable[Finding]) -> str:
    """``text`` with each finding replaced by ``<ENTITY>``.

    Overlapping (or touching-inside) findings merge into one span covering
    both, named after the higher-scoring one (the earlier one on a tie), so
    no part of either survives.
    """
    merged: list[Finding] = []
    for finding in sorted(findings, key=lambda f: (f.start, -f.end)):
        if merged and finding.start < merged[-1].end:
            last = merged[-1]
            best = last if last.score >= finding.score else finding
            merged[-1] = Finding(
                start=last.start,
                end=max(last.end, finding.end),
                entity=best.entity,
                score=max(last.score, finding.score),
            )
        else:
            merged.append(finding)
    out: list[str] = []
    cursor = 0
    for finding in merged:
        out.append(text[cursor : finding.start])
        out.append(f"<{finding.entity}>")
        cursor = finding.end
    out.append(text[cursor:])
    return "".join(out)


class PresidioSettings(BaseModel):
    """What the guard looks for. ``score_threshold``: Presidio's confidence floor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entities: tuple[str, ...] = Field(default=DEFAULT_ENTITIES, min_length=1)
    score_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    language: str = Field(default="en", min_length=2)
    spacy_model: str = Field(default="en_core_web_sm", min_length=1)


class PresidioGuard:
    """Redacts personal data in any content. Building one loads the spaCy model (seconds)."""

    def __init__(self, settings: PresidioSettings | None = None) -> None:
        self.settings = settings or PresidioSettings()
        # Use the suffix list tldextract ships, never the network (module docstring).
        os.environ.setdefault(_SUFFIX_LIST_URLS, "")
        # Imported here, not at module level: the registry loads adapters
        # lazily, and Presidio with spaCy takes seconds to import.
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider

        provider = NlpEngineProvider(
            nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [
                    {"lang_code": self.settings.language, "model_name": self.settings.spacy_model}
                ],
            }
        )
        # Any: Presidio ships without type information.
        self._analyzer: Any = AnalyzerEngine(
            nlp_engine=provider.create_engine(), supported_languages=[self.settings.language]
        )
        supported = set(self._analyzer.get_supported_entities(self.settings.language))
        unknown = sorted(set(self.settings.entities) - supported)
        if unknown:
            # A typo would silently redact less: refuse to start instead.
            raise ValueError(f"Presidio has no recognizer for {', '.join(unknown)}")
        self._lock = threading.Lock()

    async def check(self, input: GuardInput) -> Verdict:
        """``Redact`` with the findings replaced if there are any, else ``Allow``."""
        redacted = await asyncio.to_thread(self.redact, input.content)
        if redacted is None:
            return Allow()
        return Redact(content=redacted)

    def redact(self, text: str) -> str | None:
        """``text`` with each finding replaced by ``<ENTITY_TYPE>``, or ``None`` if it has none."""
        if not text.strip():
            return None
        with self._lock:
            results = self._analyzer.analyze(
                text=text,
                language=self.settings.language,
                entities=list(self.settings.entities),
                score_threshold=self.settings.score_threshold,
            )
        findings = [
            Finding(
                start=int(r.start), end=int(r.end), entity=str(r.entity_type), score=float(r.score)
            )
            for r in results
        ]
        if not findings:
            return None
        return replace_spans(text, findings)
