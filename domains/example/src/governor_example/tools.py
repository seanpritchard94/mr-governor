"""The example domain's MCP server, ``notes``, built on the MCP kit (plan 1.10).

One server instance serves one run, like ds-tools. Its subject is fixed at
start from the launch options (:class:`~governor_example.config.LaunchOptions`):
a topic and the facts a draft about it should state. The agent's tools:

- ``list_facts`` and ``list_notes`` read (unfenced, so read-only);
- ``add_note`` records a note on one fact;
- ``write_draft`` stores the draft. With no notes it refuses with the
  structured refusal code :data:`NO_NOTES`, which the domain's gate reads
  (:mod:`governor_example.gates`);
- ``score_draft`` returns the share of the facts the draft states, as the
  structured field ``score``, which the progress signal reads
  (:mod:`governor_example.progress`).

The engine-only tools are what the engine policy calls
(:mod:`governor_example.policy`): ``inspect`` (the subject's fingerprint),
``seed`` (the run's configuration) and ``report`` (the outcome's inputs).
The kit adds its standard tools (job status, ledger summary, the visit fence
and checkpoints).
"""

from __future__ import annotations

import hashlib
import json

from pydantic import Field, NonNegativeInt

from governor_core.policy.names import QualifiedTool
from governor_core.types.json import JsonValue
from governor_example.config import LaunchOptions
from governor_mcp_kit.ledger import LedgerHandle
from governor_mcp_kit.run_files import RunFiles
from governor_mcp_kit.schemas import ToolFailure, ToolOutput, ToolParams
from governor_mcp_kit.server import KitServer, ToolContext

__all__ = [
    "ADD_NOTE",
    "INSPECT",
    "LIST_FACTS",
    "LIST_NOTES",
    "NO_DRAFT",
    "NO_NOTES",
    "REPORT",
    "SCORE_DRAFT",
    "SEED",
    "TARGET",
    "TARGET_SCORE_KEY",
    "UNKNOWN_FACT",
    "WRITE_DRAFT",
    "build_server",
    "draft_score",
    "fingerprint",
    "listing_server",
]

TARGET = "notes"
"""The server's target name at the gateway."""

TARGET_SCORE_KEY = "_config_target_score"
"""The ledger key the seeding tool sets. A restore skips it (the profile's skip list)."""
NOTES_KEY = "notes"
DRAFT_KEY = "draft"

NO_NOTES = "no_notes"
"""``write_draft``'s refusal code when nothing has been noted yet."""
NO_DRAFT = "no_draft"
UNKNOWN_FACT = "unknown_fact"


def _q(tool: str) -> QualifiedTool:
    return QualifiedTool(target=TARGET, tool=tool)


LIST_FACTS = _q("list_facts")
ADD_NOTE = _q("add_note")
LIST_NOTES = _q("list_notes")
WRITE_DRAFT = _q("write_draft")
SCORE_DRAFT = _q("score_draft")
INSPECT = _q("inspect")
SEED = _q("seed")
REPORT = _q("report")


# ----- pure helpers ------------------------------------------------------------


def fingerprint(options: LaunchOptions) -> str:
    """The subject's content fingerprint: it selects a checkpoint on resume."""
    payload = json.dumps([options.topic, list(options.facts)], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _normal(text: str) -> str:
    return " ".join(text.casefold().split()).rstrip(".")


def draft_score(facts: tuple[str, ...], draft: str) -> tuple[float, list[int]]:
    """The share of ``facts`` that ``draft`` states, and the indexes of those it misses.

    A fact counts as stated when its text, with case, spacing and a final
    full stop ignored, appears in the draft. Deliberately simple: the domain
    exists to exercise the core, not to judge prose.
    """
    if not facts:
        return 0.0, []
    body = _normal(draft)
    missing = [i for i, fact in enumerate(facts) if _normal(fact) not in body]
    return (len(facts) - len(missing)) / len(facts), missing


async def _notes(ledger: LedgerHandle) -> dict[str, str]:
    """The notes so far, by fact index (a string key, as JSON keeps it)."""
    if NOTES_KEY not in await ledger.list_keys():
        return {}
    stored = await ledger.get(NOTES_KEY)
    return dict(stored) if isinstance(stored, dict) else {}


async def _draft(ledger: LedgerHandle) -> str | None:
    if DRAFT_KEY not in await ledger.list_keys():
        return None
    stored = await ledger.get(DRAFT_KEY)
    return stored if isinstance(stored, str) else None


# ----- parameters --------------------------------------------------------------


class NoParams(ToolParams):
    pass


class AddNoteParams(ToolParams):
    fact: NonNegativeInt = Field(description="The fact's index, as list_facts shows it.")
    text: str = Field(min_length=1, max_length=2000, description="The note.")


class WriteDraftParams(ToolParams):
    text: str = Field(min_length=1, max_length=20000, description="The whole draft.")


class SeedParams(ToolParams):
    target_score: float = Field(gt=0, le=1)


# ----- the server ----------------------------------------------------------------


def build_server(options: LaunchOptions, *, files: RunFiles | None = None) -> KitServer:
    """A fresh ``notes`` server for one run, over ``options``' subject."""
    kit = KitServer(
        TARGET,
        files=files,
        instructions=f"Notes and a draft on one topic ({len(options.facts)} facts).",
    )
    facts = options.facts

    @kit.tool(params=NoParams, fenced=False, description="List the topic's facts by index.")
    async def list_facts(ctx: ToolContext, params: NoParams) -> ToolOutput:
        lines = [f"Topic: {options.topic}"] + [f"{i}: {fact}" for i, fact in enumerate(facts)]
        return ToolOutput(
            message="\n".join(lines),
            data={"topic": options.topic, "facts": list[JsonValue](facts)},
        )

    @kit.tool(params=AddNoteParams, description="Record a note on one fact (replaces its note).")
    async def add_note(ctx: ToolContext, params: AddNoteParams) -> ToolOutput:
        if params.fact >= len(facts):
            raise ToolFailure(
                f"There is no fact {params.fact}; the facts are 0 to {len(facts) - 1}.",
                code=UNKNOWN_FACT,
            )
        notes = await _notes(ctx.ledger)
        notes[str(params.fact)] = params.text
        await ctx.ledger.put(NOTES_KEY, notes)
        return ToolOutput(
            message=f"Noted fact {params.fact} ({len(notes)} note(s)).",
            data={"fact": params.fact, "notes": len(notes)},
        )

    @kit.tool(params=NoParams, fenced=False, description="List the notes so far.")
    async def list_notes(ctx: ToolContext, params: NoParams) -> ToolOutput:
        notes = await _notes(ctx.ledger)
        ordered = sorted(notes.items(), key=lambda item: int(item[0]))
        lines = [f"{fact}: {text}" for fact, text in ordered] or ["No notes yet."]
        return ToolOutput(
            message="\n".join(lines),
            data={"notes": {fact: text for fact, text in ordered}},
        )

    @kit.tool(params=WriteDraftParams, description="Store the draft, replacing any earlier one.")
    async def write_draft(ctx: ToolContext, params: WriteDraftParams) -> ToolOutput:
        if not await _notes(ctx.ledger):
            raise ToolFailure(
                "There are no notes yet, so there is nothing to draft from.", code=NO_NOTES
            )
        await ctx.ledger.put(DRAFT_KEY, params.text)
        return ToolOutput(
            message=f"Stored the draft ({len(params.text)} characters).",
            data={"chars": len(params.text)},
        )

    @kit.tool(params=NoParams, description="Score the draft: the share of the facts it states.")
    async def score_draft(ctx: ToolContext, params: NoParams) -> ToolOutput:
        draft = await _draft(ctx.ledger)
        if draft is None:
            raise ToolFailure("There is no draft to score yet.", code=NO_DRAFT)
        score, missing = draft_score(facts, draft)
        return ToolOutput(
            message=f"Score: {score:.2f} ({len(facts) - len(missing)} of {len(facts)} facts).",
            data={"score": score, "missing": list[JsonValue](missing)},
        )

    @kit.engine_tool(params=NoParams, description="Describe the run's subject.")
    async def inspect(ctx: ToolContext, params: NoParams) -> ToolOutput:
        return ToolOutput(
            message=f"{options.topic}: {len(facts)} facts.",
            data={
                "topic": options.topic,
                "facts": len(facts),
                "fingerprint": fingerprint(options),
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
        draft = await _draft(ctx.ledger)
        notes = await _notes(ctx.ledger)
        score = draft_score(facts, draft)[0] if draft is not None else None
        return ToolOutput(
            message=f"{len(notes)} note(s); draft {'stored' if draft else 'missing'}.",
            data={"notes": len(notes), "draft": draft, "score": score},
        )

    return kit


def listing_server() -> KitServer:
    """The server as the list-tools entrypoint lists it (plan 6.6): its tools do not
    depend on the subject, so a placeholder topic will do."""
    return build_server(LaunchOptions(topic="catalog listing"))
