"""The research domain's own MCP server, ``library``, on the MCP kit (plan 8.2).

It grew from plan 1.10's ``notes`` server as the research-domain spec
(section 4.1) describes. One instance serves one run: it reads the run's
corpus (:class:`~governor_example.corpus.Corpus`) from the read-only datasets
mount at start, and keeps the run's evidence and answer in its ledger, so the
kit's checkpoint tools save and restore them.

Agent tools:

- ``search_corpus`` and ``list_documents`` find documents (read-only);
- ``save_evidence`` keeps a verbatim quote, checked against the library's own
  copy of the document, never against what ``fetch`` returned; it refuses with
  :data:`QUOTE_NOT_FOUND`, :data:`UNKNOWN_SOURCE` or :data:`QUOTE_LENGTH`;
- ``list_evidence`` and ``read_answer`` read (read-only);
- ``write_answer`` stores the answer, refusing with :data:`NO_EVIDENCE` or
  :data:`UNKNOWN_EVIDENCE`;
- ``check_answer`` scores it (``score``, ``coverage``, ``precision``,
  ``invalid_claims``, ``uncovered``), and reveals no key point.

Engine-only tools, for the engine policy (plan 8.3): ``inspect`` (the
fingerprints, the document count, the question and how many key points the
answer key holds, never the points themselves), ``seed`` and ``report``.
"""

from __future__ import annotations

import hashlib
import json

from pydantic import Field

from governor_core.policy.names import QualifiedTool
from governor_core.types.json import JsonObject, JsonValue
from governor_example.config import ResearchOptions
from governor_example.corpus import (
    MAX_QUOTE,
    MIN_QUOTE,
    Claim,
    Corpus,
    Evidence,
    evidence_is_valid,
    normalize,
    score_answer,
)
from governor_mcp_kit.ledger import LedgerHandle
from governor_mcp_kit.run_files import RunFiles
from governor_mcp_kit.schemas import ToolFailure, ToolOutput, ToolParams
from governor_mcp_kit.server import KitServer, ToolContext

__all__ = [
    "ANSWER_KEY",
    "CHECK_ANSWER",
    "EVIDENCE_KEY",
    "INSPECT",
    "LIST_DOCUMENTS",
    "LIST_EVIDENCE",
    "NO_ANSWER",
    "NO_EVIDENCE",
    "QUOTE_LENGTH",
    "QUOTE_NOT_FOUND",
    "READ_ANSWER",
    "REPORT",
    "SAVE_EVIDENCE",
    "SEARCH_CORPUS",
    "SEED",
    "TARGET",
    "TARGET_SCORE_KEY",
    "UNKNOWN_EVIDENCE",
    "UNKNOWN_SOURCE",
    "WRITE_ANSWER",
    "build_library",
    "run_fingerprint",
]

TARGET = "library"
"""The server's target name at the gateway."""

TARGET_SCORE_KEY = "_config_target_score"
"""The ledger key ``seed`` sets. A restore skips it (the profile's skip list, plan 8.3)."""
EVIDENCE_KEY = "evidence"
ANSWER_KEY = "answer"

QUOTE_NOT_FOUND = "quote_not_found"
UNKNOWN_SOURCE = "unknown_source"
QUOTE_LENGTH = "quote_length"
NO_EVIDENCE = "no_evidence"
"""``write_answer``'s refusal when nothing has been saved: the Draft gate reads it (8.3)."""
UNKNOWN_EVIDENCE = "unknown_evidence"
NO_ANSWER = "no_answer"


def _q(tool: str) -> QualifiedTool:
    return QualifiedTool(target=TARGET, tool=tool)


SEARCH_CORPUS = _q("search_corpus")
LIST_DOCUMENTS = _q("list_documents")
SAVE_EVIDENCE = _q("save_evidence")
LIST_EVIDENCE = _q("list_evidence")
WRITE_ANSWER = _q("write_answer")
READ_ANSWER = _q("read_answer")
CHECK_ANSWER = _q("check_answer")
INSPECT = _q("inspect")
SEED = _q("seed")
REPORT = _q("report")


def run_fingerprint(corpus: Corpus, options: ResearchOptions) -> str:
    """The run's subject: the corpus content, the question and the key points.

    It selects a checkpoint on resume, so a changed question or answer key
    never restores another subject's evidence. The memory scope (plan 8.3)
    uses the corpus fingerprint alone, so runs with other questions on the
    same corpus share what they learned.
    """
    payload = [corpus.fingerprint, options.question, options.model_dump(mode="json")["key_points"]]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


# ----- the ledger ----------------------------------------------------------------


async def _evidence(ledger: LedgerHandle) -> dict[str, Evidence]:
    if EVIDENCE_KEY not in await ledger.list_keys():
        return {}
    stored = await ledger.get(EVIDENCE_KEY)
    items = stored if isinstance(stored, list) else []
    evidence = (Evidence.model_validate(item) for item in items)
    return {e.id: e for e in evidence}


async def _answer(ledger: LedgerHandle) -> list[Claim] | None:
    if ANSWER_KEY not in await ledger.list_keys():
        return None
    stored = await ledger.get(ANSWER_KEY)
    items = stored if isinstance(stored, list) else []
    return [Claim.model_validate(item) for item in items]


def _evidence_json(evidence: dict[str, Evidence]) -> list[JsonValue]:
    return [e.model_dump(mode="json", exclude_none=True) for e in evidence.values()]


def _claims_json(claims: list[Claim]) -> list[JsonValue]:
    return [c.model_dump(mode="json") for c in claims]


# ----- parameters --------------------------------------------------------------------


class NoParams(ToolParams):
    pass


class SearchParams(ToolParams):
    query: str = Field(min_length=1, max_length=500, description="What to look for.")
    k: int = Field(default=5, ge=1, le=10, description="How many documents to return.")


class SaveEvidenceParams(ToolParams):
    url: str = Field(min_length=1, max_length=500, description="The document's URL.")
    quote: str = Field(
        min_length=1,
        max_length=2000,
        description=(
            f"A verbatim passage of the document, {MIN_QUOTE} to {MAX_QUOTE} characters, "
            "copied exactly (case and spacing are ignored)."
        ),
    )
    note: str | None = Field(default=None, max_length=500, description="Why it matters.")


class WriteAnswerParams(ToolParams):
    claims: list[Claim] = Field(
        min_length=1,
        max_length=50,
        description="The answer: each claim's text and the ids of the evidence it rests on.",
    )


class SeedParams(ToolParams):
    target_score: float = Field(gt=0, le=1)


# ----- the server --------------------------------------------------------------------


def build_library(
    options: ResearchOptions, corpus: Corpus, *, files: RunFiles | None = None
) -> KitServer:
    """A fresh ``library`` server for one run, over ``corpus``."""
    if corpus.name != options.corpus:
        raise ValueError(f"the run names corpus {options.corpus!r}, not {corpus.name!r}")
    kit = KitServer(
        TARGET,
        files=files,
        instructions=f"A library of {len(corpus.documents)} documents, for one research question.",
    )
    key_points = options.key_points
    unknown = sorted({s for p in key_points for s in p.sources if corpus.by_id(s) is None})
    if unknown:
        # A point no evidence can cover would hold every run's score down unseen.
        raise ValueError(f"key points name documents the corpus does not hold: {unknown}")

    @kit.tool(
        params=SearchParams,
        fenced=False,
        description="Search the library: the best documents for a query, with snippets.",
    )
    async def search_corpus(ctx: ToolContext, params: SearchParams) -> ToolOutput:
        hits = corpus.search(params.query, params.k)
        lines = [f"{h.document.title} ({h.document.url}): {h.snippet}" for h in hits]
        return ToolOutput(
            message="\n".join(lines) or "No document matches that query.",
            data={
                "hits": [
                    {
                        "doc_id": h.document.id,
                        "title": h.document.title,
                        "url": h.document.url,
                        "score": h.score,
                    }
                    for h in hits
                ]
            },
        )

    @kit.tool(params=NoParams, fenced=False, description="List every document in the library.")
    async def list_documents(ctx: ToolContext, params: NoParams) -> ToolOutput:
        docs: list[JsonValue] = [
            {"doc_id": d.id, "title": d.title, "url": d.url} for d in corpus.documents
        ]
        lines = [f"{d.id}: {d.title} ({d.url})" for d in corpus.documents]
        return ToolOutput(
            message="\n".join(lines) or "The library is empty.",
            data={"count": len(docs), "documents": docs},
        )

    @kit.tool(
        params=SaveEvidenceParams,
        description="Save a verbatim quote from a library document as evidence.",
    )
    async def save_evidence(ctx: ToolContext, params: SaveEvidenceParams) -> ToolOutput:
        document = corpus.by_url(params.url)
        if document is None:
            raise ToolFailure(
                f"{params.url} is not a library document; list_documents gives their URLs.",
                code=UNKNOWN_SOURCE,
            )
        length = len(normalize(params.quote))
        if not MIN_QUOTE <= length <= MAX_QUOTE:
            raise ToolFailure(
                f"A quote must be {MIN_QUOTE} to {MAX_QUOTE} characters; this one is {length}.",
                code=QUOTE_LENGTH,
            )
        candidate = Evidence(id="", url=document.url, quote=params.quote, note=params.note)
        if not evidence_is_valid(corpus, candidate):
            raise ToolFailure(
                f"That passage is not in {document.url}. Copy the quote exactly from the text.",
                code=QUOTE_NOT_FOUND,
            )
        evidence = await _evidence(ctx.ledger)
        quote = normalize(params.quote)
        for existing in evidence.values():
            if existing.url == document.url and normalize(existing.quote) == quote:
                return ToolOutput(
                    message=f"Already saved as {existing.id}.",
                    data={"evidence_id": existing.id, "count": len(evidence)},
                )
        saved = candidate.model_copy(update={"id": f"e{len(evidence) + 1}"})
        evidence[saved.id] = saved
        await ctx.ledger.put(EVIDENCE_KEY, _evidence_json(evidence))
        return ToolOutput(
            message=f"Saved as {saved.id} ({len(evidence)} item(s) of evidence).",
            data={"evidence_id": saved.id, "count": len(evidence)},
        )

    @kit.tool(params=NoParams, fenced=False, description="List the evidence saved so far.")
    async def list_evidence(ctx: ToolContext, params: NoParams) -> ToolOutput:
        evidence = await _evidence(ctx.ledger)
        lines = [f"{e.id} ({e.url}): {e.quote}" for e in evidence.values()]
        return ToolOutput(
            message="\n".join(lines) or "No evidence saved yet.",
            data={"count": len(evidence), "evidence": _evidence_json(evidence)},
        )

    @kit.tool(
        params=WriteAnswerParams,
        description="Store the answer as claims citing evidence ids, replacing any earlier one.",
    )
    async def write_answer(ctx: ToolContext, params: WriteAnswerParams) -> ToolOutput:
        evidence = await _evidence(ctx.ledger)
        if not evidence:
            raise ToolFailure(
                "No evidence is saved yet, so there is nothing to cite.", code=NO_EVIDENCE
            )
        unknown = sorted({i for c in params.claims for i in c.evidence_ids} - evidence.keys())
        if unknown:
            raise ToolFailure(
                f"No evidence has the id(s) {', '.join(unknown)}; list_evidence gives the ids.",
                code=UNKNOWN_EVIDENCE,
            )
        await ctx.ledger.put(ANSWER_KEY, _claims_json(params.claims))
        # Each claim with the quotes it cites: the tool span's output is what
        # the offline faithfulness judge reads (evals/phoenix, plan 8.3).
        lines = [f"Stored the answer ({len(params.claims)} claim(s))."]
        for index, claim in enumerate(params.claims):
            lines.append(f"Claim {index}: {claim.text}")
            lines += [f"  {i} ({evidence[i].url}): {evidence[i].quote}" for i in claim.evidence_ids]
        return ToolOutput(message="\n".join(lines), data={"claims": len(params.claims)})

    @kit.tool(params=NoParams, fenced=False, description="Read the current answer.")
    async def read_answer(ctx: ToolContext, params: NoParams) -> ToolOutput:
        claims = await _answer(ctx.ledger) or []
        lines = [f"{i}: {c.text} [{', '.join(c.evidence_ids)}]" for i, c in enumerate(claims)]
        return ToolOutput(
            message="\n".join(lines) or "No answer yet.",
            data={"claims": _claims_json(claims)},
        )

    @kit.tool(
        params=NoParams,
        fenced=False,
        description=(
            "Score the answer: coverage of what a complete answer says, times the share of "
            "claims whose cited evidence is valid."
        ),
    )
    async def check_answer(ctx: ToolContext, params: NoParams) -> ToolOutput:
        claims = await _answer(ctx.ledger)
        if claims is None:
            raise ToolFailure("There is no answer to check yet.", code=NO_ANSWER)
        result = score_answer(corpus, await _evidence(ctx.ledger), claims, key_points)
        invalid = ", ".join(map(str, result.invalid_claims)) or "none"
        return ToolOutput(
            message=(
                f"Score {result.score:.2f}: coverage {result.coverage:.2f}, precision "
                f"{result.precision:.2f}; invalid claims: {invalid}; "
                f"{result.uncovered} point(s) not covered."
            ),
            data=result.model_dump(mode="json"),
        )

    @kit.engine_tool(params=NoParams, description="Describe the run's corpus and question.")
    async def inspect(ctx: ToolContext, params: NoParams) -> ToolOutput:
        return ToolOutput(
            message=f"{corpus.name}: {len(corpus.documents)} documents. {options.question}",
            data={
                "corpus": corpus.name,
                "documents": len(corpus.documents),
                "question": options.question,
                "key_point_count": len(key_points),
                "fingerprint": run_fingerprint(corpus, options),
                "corpus_fingerprint": corpus.fingerprint,
            },
        )

    @kit.engine_tool(params=SeedParams, description="Seed the run's configuration.")
    async def seed(ctx: ToolContext, params: SeedParams) -> ToolOutput:
        await ctx.ledger.put(TARGET_SCORE_KEY, params.target_score)
        return ToolOutput(
            message=f"Target score {params.target_score}.",
            data={"target_score": params.target_score},
        )

    @kit.engine_tool(params=NoParams, description="What the run produced, for its outcome.")
    async def report(ctx: ToolContext, params: NoParams) -> ToolOutput:
        evidence = await _evidence(ctx.ledger)
        claims = await _answer(ctx.ledger)
        data: JsonObject = {
            "answer": _claims_json(claims) if claims is not None else None,
            "evidence": _evidence_json(evidence),
            "evidence_count": len(evidence),
        }
        if claims is not None:
            scored = score_answer(corpus, evidence, claims, key_points)
            data.update(scored.model_dump(mode="json"))
        return ToolOutput(
            message=f"{len(evidence)} item(s) of evidence; answer "
            f"{'stored' if claims is not None else 'missing'}.",
            data=data,
        )

    return kit
