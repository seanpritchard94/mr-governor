"""Parameter helpers (ported from GOVERNOR's test_params_string_coercion.py), results and refs."""

import asyncio

import pytest
from pydantic import ValidationError

from governor_mcp_kit.ledger import StateLedger
from governor_mcp_kit.sanitizer import (
    InvalidObjectRefError,
    LedgerRef,
    ledger_ref_fields,
    validate_object_refs,
)
from governor_mcp_kit.schemas import (
    JsonDict,
    JsonListDict,
    ToolFailure,
    ToolOutput,
    ToolParams,
    coerce_json_object,
    render,
)


class FitParams(ToolParams):
    dataset: LedgerRef
    test_data: LedgerRef | None = None
    target_col: str
    params: JsonDict = None
    grid: JsonListDict = None


class TestCoerceHelper:
    def test_passes_through_dict(self) -> None:
        d = {"n_estimators": 100}
        assert coerce_json_object(d) is d

    def test_passes_through_none(self) -> None:
        assert coerce_json_object(None) is None

    def test_parses_json_string_to_dict(self) -> None:
        assert coerce_json_object('{"n": 2000, "f": 0.5}') == {"n": 2000, "f": 0.5}

    def test_invalid_json_string_returns_unchanged(self) -> None:
        assert coerce_json_object("{not real json}") == "{not real json}"


def test_dict_params_accept_a_json_string_a_dict_or_none() -> None:
    as_text = FitParams.model_validate({"dataset": "d", "target_col": "y", "params": '{"n": 5}'})
    as_dict = FitParams.model_validate({"dataset": "d", "target_col": "y", "params": {"n": 5}})
    assert as_text.params == as_dict.params == {"n": 5}
    assert FitParams.model_validate({"dataset": "d", "target_col": "y"}).params is None
    grid = FitParams.model_validate({"dataset": "d", "target_col": "y", "grid": '{"a": [1, 2]}'})
    assert grid.grid == {"a": [1, 2]}


def test_garbage_strings_still_fail() -> None:
    with pytest.raises(ValidationError):
        FitParams.model_validate({"dataset": "d", "target_col": "y", "params": "{nope}"})


def test_unknown_arguments_fail() -> None:
    with pytest.raises(ValidationError):
        FitParams.model_validate({"dataset": "d", "target_col": "y", "typo": 1})


def test_ref_fields_are_found_through_unions() -> None:
    assert ledger_ref_fields(FitParams) == ("dataset", "test_data")
    assert FitParams.model_json_schema()["properties"]["dataset"]["x-ledger-ref"] is True


def test_a_missing_ref_names_the_closest_keys() -> None:
    ledger = StateLedger()

    async def body() -> None:
        await ledger.put("dataset_clean", 1)
        await ledger.put("other", 2)
        await validate_object_refs(FitParams(dataset="dataset_clean", target_col="y"), ledger)
        with pytest.raises(InvalidObjectRefError) as caught:
            await validate_object_refs(FitParams(dataset="dataset_clen", target_col="y"), ledger)
        assert caught.value.param == "dataset"
        assert "Did you mean: ['dataset_clean']" in str(caught.value)
        with pytest.raises(InvalidObjectRefError):
            await validate_object_refs(
                FitParams(dataset="other", test_data="missing", target_col="y"), ledger
            )

    asyncio.run(body())


def test_output_puts_the_message_in_text_and_structured_content() -> None:
    rendered = render(ToolOutput(message="fitted", data={"score": 0.9}))
    assert rendered.text == "fitted"
    assert rendered.structured_content == {"message": "fitted", "score": 0.9}
    assert not rendered.is_error


def test_a_failure_carries_the_core_refusal_code() -> None:
    rendered = render(ToolFailure("refused: resampled split", code="resampled_split").output())
    assert rendered.is_error
    assert rendered.structured_content == {
        "message": "refused: resampled split",
        "refusal_code": "resampled_split",
    }


def test_data_may_not_hold_message() -> None:
    with pytest.raises(ValidationError):
        ToolOutput(message="m", data={"message": "x"})


class DefaultRefParams(ToolParams):
    test_data: LedgerRef = "test_data"


def test_only_refs_the_caller_sent_are_checked() -> None:
    # GOVERNOR checked only the arguments a call carried: a default ref names
    # a key the tool handles itself when it is absent (1.2).
    ledger = StateLedger()

    async def body() -> None:
        await validate_object_refs(DefaultRefParams(), ledger)
        with pytest.raises(InvalidObjectRefError):
            await validate_object_refs(DefaultRefParams(test_data="test_data"), ledger)

    asyncio.run(body())
