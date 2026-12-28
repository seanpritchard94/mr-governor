"""GOVERNOR's finished runs as DS facts (plan 4.6, ``pack.backfill``), on real GOVERNOR results."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from governor_core.memory_import import HistoryFormatError, HistoryReader, HistorySource
from governor_core.memory_policy import RecalledMemory, check_rendered
from governor_core.types.messages import Source
from governor_data_science.pack import DataSciencePack
from governor_data_science.pack.memory import (
    BACKTRACK,
    BEST_RECIPE,
    KINDS,
    PHASE_NOTE,
    RUN_OUTCOME,
    DsMemoryPolicy,
    memory_scope,
)
from governor_data_science.pack.preflight import DatasetInspection

FIXTURES = Path(__file__).parents[1] / "fixtures" / "governor-results"
TITANIC = "2026-04-19-13-07-46-Titanic-Dataset"
HEART = "2026-04-20-14-28-02-heart-disease-all"
PLAYGROUND = "2026-06-12-19-27-14-playground-series-s6e5-a"


def source(name: str) -> HistorySource:
    directory = FIXTURES / name
    return HistorySource(
        name=name, files={p.name: p.read_text() for p in directory.iterdir() if p.suffix != ".md"}
    )


def test_the_packs_memory_policy_reads_history() -> None:
    policy = DataSciencePack().memory_policy()
    assert isinstance(policy, HistoryReader)


def test_an_early_summary_gives_the_outcome_and_each_phases_notes() -> None:
    run = DsMemoryPolicy().read_history(source(TITANIC))
    assert run.run_id == f"governor-{TITANIC}"
    assert run.dataset == "data/Titanic-Dataset.csv"
    assert run.parameters == {"target_col": "Survived"}
    kinds = [fact.kind for fact in run.facts]
    assert kinds == [RUN_OUTCOME] + [PHASE_NOTE] * 6
    outcome = run.facts[0]
    assert outcome.content.startswith(
        f"GOVERNOR run {TITANIC} (classification, target column Survived) ended with "
        "unrecorded after 6 visits."
    )
    assert "accuracy 0.8659" in outcome.content
    assert outcome.evidence["source"] == "governor"
    assert outcome.evidence["source_run"] == TITANIC
    assert outcome.evidence["phases"] == [
        f"{phase}:success"
        for phase in ("EDA", "Cleaning", "FeatureEngineering", "Modeling", "Tuning", "Evaluation")
    ]
    eda = run.facts[1]
    assert eda.content.startswith(f"In EDA (GOVERNOR run {TITANIC}, visit 0), the agent's closing")
    assert "Cabin" in eda.content
    assert eda.evidence == {
        "run_id": run.run_id,
        "source": "governor",
        "source_run": TITANIC,
        "phase": "EDA",
        "visit": 0,
        "trigger": "success",
    }


def test_backtracks_keep_their_reason_and_a_stale_best_model_is_said() -> None:
    run = DsMemoryPolicy().read_history(source(HEART))
    backtracks = [fact for fact in run.facts if fact.kind == BACKTRACK]
    assert [b.evidence["phase"] for b in backtracks] == ["Tuning", "Modeling"]
    assert backtracks[0].content.startswith(
        f"Tuning (GOVERNOR run {HEART}, visit 4) did not go forward: it ended with "
        "below_threshold. The stated reason:"
    )
    outcome = run.facts[0]
    assert "ended with global_stagnation after 7 visits" in outcome.content
    assert "Its best model was stale: resample with method='random_oversample'" in outcome.content


def test_a_late_summary_gives_the_best_score_and_recipe() -> None:
    run = DsMemoryPolicy().read_history(source(PLAYGROUND))
    outcome = run.facts[0]
    assert "Its best roc_auc was 0.9512." in outcome.content
    assert outcome.evidence["metric"] == "roc_auc"
    [recipe] = [fact for fact in run.facts if fact.kind == BEST_RECIPE]
    config = json.loads(recipe.content.split("): ", 1)[1])
    assert config["fit_tool"] == "rank_average_ensembles"
    assert config["recipe"][0] == "concat_train_test"
    assert run.dataset == "kaggle/input/competitions/playground-series-s6e5-a"


def test_every_imported_kind_is_one_the_policy_primes_and_renders_as_memory() -> None:
    policy = DsMemoryPolicy()
    run = policy.read_history(source(HEART))
    assert {fact.kind for fact in run.facts} <= KINDS
    query = policy.priming_query("EDA", None)
    assert query is not None and PHASE_NOTE in query.kinds
    recalled = [
        RecalledMemory(id=str(n), kind=f.kind, content=f.content, source_hash="fp")
        for n, f in enumerate(run.facts)
    ]
    scope = memory_scope(
        DatasetInspection(columns=("num",), fingerprint="fp", schema_hash="abc"), None
    )
    assert scope is not None
    sections = policy.render("EDA", recalled, scope)
    check_rendered(sections, recalled)
    assert sum(1 for s in sections if s.source is Source.MEMORY) == len(recalled)


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ({"audit.jsonl": ""}, "no summary.json"),
        ({"summary.json": "not json"}, "not a GOVERNOR summary"),
        ({"summary.json": json.dumps({"dataset": "d"})}, "not a GOVERNOR summary"),
    ],
)
def test_a_directory_that_is_not_a_governor_run_is_refused(
    files: dict[str, str], message: str
) -> None:
    with pytest.raises(HistoryFormatError, match=message):
        DsMemoryPolicy().read_history(HistorySource(name="x", files=files))


def test_audit_lines_that_do_not_parse_are_skipped() -> None:
    summary = json.dumps({"target_column": "y", "phases_visited": ["EDA"]})
    audit = "\n".join(
        [
            "{not json",
            json.dumps({"event": "transition", "from_phase": "EDA", "trigger": "success"}),
            json.dumps({"event": "tool_call", "phase": "EDA", "tool": "x"}),
            json.dumps(
                {"event": "transition", "from_phase": "EDA", "trigger": "loop", "reasoning": "r"}
            ),
        ]
    )
    run = DsMemoryPolicy().read_history(
        HistorySource(name="x", files={"summary.json": summary, "audit.jsonl": audit})
    )
    # A forward transition without notes leaves no fact; the backtrack keeps its reason.
    assert [f.kind for f in run.facts] == [RUN_OUTCOME, BACKTRACK]
    assert run.facts[1].content.endswith("The stated reason: r")
