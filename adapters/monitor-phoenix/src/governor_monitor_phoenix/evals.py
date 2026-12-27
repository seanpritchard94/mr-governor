"""Phoenix eval definitions: their manifest, and what an evaluator sees of a span.

A domain pack keeps the evaluators attached to its Phoenix project as files
(a ``manifest.json``, code evaluators and judge prompts), as GOVERNOR's
``evals/phoenix/`` did. Phoenix holds the live copy; the files record what
it was set to, so it can be reviewed, diffed and recreated.

This module gives those files a schema (:class:`EvalManifest`) and models
the parts of Phoenix an evaluator depends on, so a pack can test each
evaluator's span filter and code against the spans this adapter exports:

- :func:`span_view` turns an exported span into what Phoenix shows an
  evaluator: its OpenInference ``span_kind``, its name, its input and output
  values, and its attributes nested at the dots
  (:func:`nest_attributes`);
- :func:`matches` evaluates a span filter (``span_kind == 'AGENT' and
  attributes['governor']['phase.has_inbound_directive'] == True``);
- :func:`run_code_evaluator` runs a code evaluator's ``evaluate`` with its
  arguments bound by name, as Phoenix's sandbox does.

They model Phoenix's observed behaviour, not its implementation: the filter
language here is the subset the definitions use, and an expression outside
it raises :class:`UnsupportedFilterError` rather than guessing.
"""

from __future__ import annotations

import ast
import inspect
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal

from openinference.semconv.trace import SpanAttributes
from opentelemetry.sdk.trace import ReadableSpan
from pydantic import BaseModel, ConfigDict, Field

from governor_core.types.json import JsonObject, JsonValue

__all__ = [
    "CodeEvaluator",
    "EvalManifest",
    "JudgeModel",
    "LlmJudge",
    "OutputConfig",
    "OutputValue",
    "PhoenixSpanView",
    "UnsupportedFilterError",
    "load_manifest",
    "matches",
    "nest_attributes",
    "run_code_evaluator",
    "span_view",
]


# ----- The manifest ---------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class OutputType(StrEnum):
    CATEGORICAL = "CATEGORICAL"
    CONTINUOUS = "CONTINUOUS"


class OutputValue(_Strict):
    label: str
    score: float | None = None


class OutputConfig(_Strict):
    name: str
    type: OutputType
    optimization_direction: Literal["MAXIMIZE", "MINIMIZE", "NONE"]
    description: str = ""
    values: tuple[OutputValue, ...] = ()
    lower_bound: float | None = None
    upper_bound: float | None = None


class _Evaluator(_Strict):
    name: str = Field(pattern=r"^[a-z][a-z0-9-]*$")
    description: str
    evaluation_target: Literal["SPAN"]
    filter_condition: str
    sampling_rate: float = Field(ge=0, le=1)
    tracing_enabled: bool
    output_configs: tuple[OutputConfig, ...] = Field(min_length=1)


class CodeEvaluator(_Evaluator):
    language: Literal["PYTHON"]
    source: str
    """Path of the evaluator's code, relative to the manifest."""


class JudgeModel(_Strict):
    provider: str
    name: str
    max_tokens: int = Field(gt=0)
    thinking: JsonObject | None = None


class LlmJudge(_Evaluator):
    prompt: str
    """Path of the judge's prompt (``## System`` and ``## User`` sections)."""
    model: JudgeModel
    output_tool: JsonObject


class EvalManifest(_Strict):
    comment: str = Field(default="", alias="_comment")
    project: str
    code_evaluators: tuple[CodeEvaluator, ...] = ()
    llm_judges: tuple[LlmJudge, ...] = ()


def load_manifest(path: Path) -> EvalManifest:
    return EvalManifest.model_validate_json(path.read_text(encoding="utf-8"))


# ----- What Phoenix shows an evaluator -------------------------------------------------


@dataclass(frozen=True, slots=True)
class PhoenixSpanView:
    name: str
    span_kind: str
    attributes: JsonObject
    input_value: str | None
    output_value: str | None


def _json_value(value: object) -> JsonValue:
    if isinstance(value, tuple | list):
        return [_json_value(v) for v in value]
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return str(value)


def nest_attributes(flat: Mapping[str, JsonValue]) -> JsonObject:
    """Nest dotted keys, as Phoenix does when it shows a span's attributes.

    ``governor.phase.tool_calls`` becomes ``{"governor": {"phase": {"tool_calls":
    ...}}}``, except where a key is both a value and a prefix: ``governor.phase``
    (the phase's name) is a string, so ``governor.phase.tool_calls`` stays
    dotted under ``governor`` as ``"phase.tool_calls"``. That is why the
    definitions' filters say ``attributes['governor']['phase.has_inbound_directive']``
    and their code reads attributes with a tolerant lookup.
    """
    leaves = set(flat)
    nested: JsonObject = {}
    for key, value in flat.items():
        parts = key.split(".")
        node = nested
        depth = 0
        # Descend while the prefix so far is not itself a value.
        while depth < len(parts) - 1 and ".".join(parts[: depth + 1]) not in leaves:
            child = node.setdefault(parts[depth], {})
            if not isinstance(child, dict):
                break
            node = child
            depth += 1
        node[".".join(parts[depth:])] = value
    return nested


def span_view(span: ReadableSpan) -> PhoenixSpanView:
    raw = {k: _json_value(v) for k, v in (span.attributes or {}).items()}
    kind = raw.get(SpanAttributes.OPENINFERENCE_SPAN_KIND)
    input_value = raw.get(SpanAttributes.INPUT_VALUE)
    output_value = raw.get(SpanAttributes.OUTPUT_VALUE)
    return PhoenixSpanView(
        name=span.name,
        span_kind=kind if isinstance(kind, str) else "UNKNOWN",
        attributes=nest_attributes(raw),
        input_value=input_value if isinstance(input_value, str) else None,
        output_value=output_value if isinstance(output_value, str) else None,
    )


# ----- Span filters -----------------------------------------------------------------


class UnsupportedFilterError(ValueError):
    """A filter uses syntax this model of Phoenix's filter language does not cover."""


class _Missing:
    """An attribute the span does not have. Compares unequal to everything."""


_MISSING = _Missing()

_COMPARE: Mapping[type[ast.cmpop], Callable[[object, object], bool]] = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.In: lambda a, b: isinstance(b, list | tuple | str | dict) and a in b,
    ast.NotIn: lambda a, b: not (isinstance(b, list | tuple | str | dict) and a in b),
}


def _eval(node: ast.expr, names: Mapping[str, object]) -> object:
    match node:
        case ast.BoolOp(op=ast.And(), values=values):
            return all(_truthy(_eval(v, names)) for v in values)
        case ast.BoolOp(op=ast.Or(), values=values):
            return any(_truthy(_eval(v, names)) for v in values)
        case ast.UnaryOp(op=ast.Not(), operand=operand):
            return not _truthy(_eval(operand, names))
        case ast.Compare(left=left, ops=ops, comparators=comparators):
            current = _eval(left, names)
            for op, right in zip(ops, comparators, strict=True):
                compare = _COMPARE.get(type(op))
                if compare is None:
                    raise UnsupportedFilterError(f"comparison {type(op).__name__}")
                other = _eval(right, names)
                if isinstance(current, _Missing) or isinstance(other, _Missing):
                    if not isinstance(op, ast.NotEq | ast.NotIn):
                        return False
                elif not compare(current, other):
                    return False
                current = other
            return True
        case ast.Name(id=name) if name in names:
            return names[name]
        case ast.Constant(value=value) if isinstance(value, str | int | float | bool | None):
            return value
        case ast.Subscript(value=container, slice=ast.Constant(value=str() as key)):
            parent = _eval(container, names)
            return parent.get(key, _MISSING) if isinstance(parent, dict) else _MISSING
        case _:
            raise UnsupportedFilterError(ast.dump(node))


def _truthy(value: object) -> bool:
    return False if isinstance(value, _Missing) else bool(value)


def matches(condition: str, view: PhoenixSpanView) -> bool:
    """Whether ``view`` passes the span filter ``condition``."""
    try:
        tree = ast.parse(condition, mode="eval")
    except SyntaxError as exc:
        raise UnsupportedFilterError(condition) from exc
    names: Mapping[str, object] = {
        "span_kind": view.span_kind,
        "name": view.name,
        "attributes": view.attributes,
    }
    return _truthy(_eval(tree.body, names))


# ----- Code evaluators -----------------------------------------------------------------


def run_code_evaluator(source: str, view: PhoenixSpanView) -> JsonObject:
    """Run a code evaluator on ``view`` and return its result.

    Its ``evaluate`` takes any of ``input``, ``output`` and ``metadata``,
    bound by name. The code is the domain pack's own file, so it runs in
    this process (Phoenix runs it in a stdlib-only sandbox).
    """
    namespace: dict[str, object] = {}
    exec(compile(source, "<evaluator>", "exec"), namespace)  # noqa: S102  # the pack's own evaluator source, under test
    evaluate = namespace.get("evaluate")
    if not callable(evaluate):
        raise ValueError("a code evaluator must define evaluate()")
    arguments: dict[str, object] = {
        "input": {"value": view.input_value},
        "output": {"value": view.output_value},
        "metadata": {
            "attributes": view.attributes,
            "name": view.name,
            "span_kind": view.span_kind,
        },
    }
    bound = {p: arguments[p] for p in inspect.signature(evaluate).parameters}
    result = evaluate(**bound)
    if not isinstance(result, dict):
        raise ValueError(f"evaluate() returned {type(result).__name__}, not a dict")
    return json.loads(json.dumps(result))  # type: ignore[no-any-return]  # a JSON round trip yields a JSON object
