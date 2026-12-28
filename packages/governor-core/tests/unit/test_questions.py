"""The question catalog (plan 5.3): versioned, digest-pinned question data."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from governor_core.lifecycle import LifecycleSchema
from governor_core.ports.decisions import Question, QuestionKind
from governor_core.ports.domain import StubDomainPack
from governor_core.questions import (
    QuestionCatalog,
    QuestionCatalogError,
    UnknownQuestionError,
    core_question_catalog,
    parse_question_catalog,
    question_digest,
)


def _question(name: str = "test.q", version: int = 1, instructions: str = "Is it so?") -> Question:
    return Question(
        name=name, version=version, kind=QuestionKind.PREDICATE, instructions=instructions
    )


def _entry(question: Question, digest: str | None = None) -> str:
    options = f"    options: [{', '.join(question.options)}]\n" if question.options else ""
    return (
        f"  - name: {question.name}\n"
        f"    version: {question.version}\n"
        f"    kind: {question.kind.value}\n"
        f"{options}"
        f"    instructions: |\n      {question.instructions}\n"
        f"    digest: {digest or question_digest(question)}\n"
    )


def _file(*entries: str) -> str:
    return "questions:\n" + "".join(entries)


def test_the_core_catalog_loads_its_generic_questions() -> None:
    catalog = core_question_catalog()
    assert catalog.names() == [
        "transition.justified",
        "transition.directive-applied",
        "memory.durable-specific",
        "guard.injection",
        "guard.secret-disclosure",
        "guard.risky-call",
    ]
    assert all(q.kind is QuestionKind.PREDICATE for q in catalog.questions)
    assert all(not q.instructions.endswith("\n") for q in catalog.questions)


def test_a_file_round_trips_through_its_digests() -> None:
    first, second = _question(version=1), _question(version=2, instructions="Is it really so?")
    choice = Question(
        name="test.pick",
        version=1,
        kind=QuestionKind.CHOICE,
        instructions="Which?",
        options=("a", "b"),
    )
    catalog = parse_question_catalog(_file(_entry(first), _entry(second), _entry(choice)))
    assert catalog.refs() == ["test.q@v1", "test.q@v2", "test.pick@v1"]
    assert catalog.get("test.q", 1) == first
    assert catalog.latest("test.q") == second
    assert catalog.resolve("test.pick@v1") == choice
    assert catalog.versions("test.q") == [1, 2]


def test_changed_content_under_the_same_version_fails_to_load() -> None:
    original = _question()
    edited = _question(instructions="Is it not so?")
    with pytest.raises(
        ValidationError, match=r"does not match its digest .*" + question_digest(edited)
    ):
        parse_question_catalog(_file(_entry(edited, digest=question_digest(original))))


def test_the_digest_covers_content_not_name_or_version() -> None:
    base = _question()
    assert question_digest(base) == question_digest(_question(name="other.q", version=7))
    assert question_digest(base) != question_digest(_question(instructions="Is it so"))
    score = Question(
        name="test.s",
        version=1,
        kind=QuestionKind.SCORE,
        instructions="Is it so?",
        options=("lo", "hi"),
    )
    reordered = score.model_copy(update={"options": ("hi", "lo")})
    assert question_digest(score) != question_digest(reordered)
    assert question_digest(score) != question_digest(base)


def test_a_repeated_version_is_rejected() -> None:
    q = _question()
    with pytest.raises(ValidationError, match="repeat"):
        parse_question_catalog(_file(_entry(q), _entry(q)))


def test_repeated_keys_and_unknown_fields_are_rejected() -> None:
    q = _question()
    with pytest.raises(QuestionCatalogError, match="not valid YAML"):
        parse_question_catalog(_file(_entry(q) + "    version: 2\n"))
    with pytest.raises(ValidationError, match="Extra inputs"):
        parse_question_catalog(_file(_entry(q) + "    threshold: 0.5\n"))


def test_an_entry_must_be_a_valid_question() -> None:
    bad = (
        "  - name: test.q\n    version: 1\n    kind: predicate\n    options: [a, b]\n    instructions: x\n    digest: sha256:"
        + "0" * 64
        + "\n"
    )
    with pytest.raises(ValidationError, match="no options"):
        parse_question_catalog(_file(bad))


def test_a_namespace_binds_every_name() -> None:
    inside, outside = _question(name="dom.q"), _question(name="other.q")
    assert parse_question_catalog(_file(_entry(inside)), namespace="dom").names() == ["dom.q"]
    with pytest.raises(QuestionCatalogError, match=r"dom\.<question>.*other\.q"):
        parse_question_catalog(_file(_entry(inside), _entry(outside)), namespace="dom")
    with pytest.raises(QuestionCatalogError, match="domain"):
        # "dom" is not a prefix of "domain.q" in the namespace sense.
        parse_question_catalog(_file(_entry(_question(name="domain.q"))), namespace="dom")


def test_an_empty_file_is_an_empty_catalog() -> None:
    assert parse_question_catalog("").questions == ()
    assert parse_question_catalog("questions: []\n").questions == ()


def test_unknown_lookups_fail_loudly() -> None:
    catalog = QuestionCatalog(questions=(_question(),))
    with pytest.raises(UnknownQuestionError, match="test.q@v2"):
        catalog.get("test.q", 2)
    with pytest.raises(UnknownQuestionError):
        catalog.latest("test.other")
    for ref in ("test.q", "test.q@v0", "test.q@1", "Test.q@v1"):
        with pytest.raises(UnknownQuestionError):
            catalog.resolve(ref)


def test_merge_joins_owners_and_refuses_a_shared_name() -> None:
    core = core_question_catalog()
    domain = QuestionCatalog(
        questions=(_question(name="dom.q"), _question(name="dom.q", version=2))
    )
    merged = core.merge(domain)
    assert merged.refs() == [*core.refs(), "dom.q@v1", "dom.q@v2"]
    shadow = QuestionCatalog(questions=(_question(name="transition.justified", version=9),))
    with pytest.raises(QuestionCatalogError, match=r"transition\.justified"):
        core.merge(domain, shadow)


def test_a_question_names_itself_by_ref() -> None:
    assert _question(version=3).ref == "test.q@v3"


def test_the_stub_pack_has_an_empty_catalog_unless_given_one(
    example_schema: LifecycleSchema,
) -> None:
    assert StubDomainPack(example_schema).questions() == QuestionCatalog()
    given = QuestionCatalog(questions=(_question(name="example.q"),))
    assert StubDomainPack(example_schema, questions=given).questions() is given


def test_whitespace_only_instructions_are_rejected() -> None:
    entry = (
        "  - name: test.q\n    version: 1\n    kind: predicate\n"
        '    instructions: "   "\n    digest: sha256:' + "0" * 64 + "\n"
    )
    with pytest.raises(ValidationError, match="at least 1 character"):
        parse_question_catalog(_file(entry))
