"""``RegexGuard``: block or redact what deterministic rules match, less what an allowlist exempts.

The cheapest links of a guard chain (architecture 7.6): no model, no
network, the same verdict for the same content every time.

- **Rules.** Each :class:`Rule` is a named pattern with an action. A
  ``block`` match blocks the content; a ``redact`` match is replaced by the
  rule's replacement (``<REDACTED:rule-name>`` by default). Any block wins
  over every redaction. Overlapping redactions merge into one span, so no
  part of either survives.
- **Rule sets.** :data:`RULE_SETS` holds the built-in rules a deployment
  selects by name: ``secrets`` (provider and platform API keys, private
  keys, JWTs and bearer tokens; redacted) and ``injection-markers`` (chat
  template tokens and "ignore previous instructions"; blocked). A
  deployment adds its own rules beside them.
- **Allowlists.** A match that an allowlist pattern matches in full is
  exempt: the guard-wide ``allow`` list applies to every rule, a rule's own
  ``allow`` list to that rule. An allowlist only narrows a rule, so it can
  never make the guard block or redact more.
- **Reasons never quote the content.** A block's reason names the rules
  that matched, never the matched text: a reason reaches logs and the
  gateway's client, and the match may be the secret.
- **Bounded time.** Patterns run on the ``regex`` engine with a timeout
  shared by every rule of one check. A check that runs out raises
  :class:`RuleTimeoutError`, which the chain turns into a block that is not
  cached (it fails closed). The check runs in a worker thread, so a slow
  scan never stalls the event loop.
- **Patterns are validated at start.** A pattern that does not compile, or
  that matches the empty string (it would match everywhere), stops the
  guard from loading; the guard port fails closed.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Self

import regex
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, field_validator, model_validator

from governor_core.ports.guard import Allow, Block, GuardInput, Redact, Verdict

__all__ = [
    "RULE_SETS",
    "RegexGuard",
    "RegexSettings",
    "Rule",
    "RuleAction",
    "RuleTimeoutError",
]

_NAME = r"^[a-z][a-z0-9-]*(\.[a-z0-9-]+)*$"


class RuleAction(StrEnum):
    BLOCK = "block"
    REDACT = "redact"


class RuleTimeoutError(Exception):
    """The rules did not finish within the guard's timeout. The chain blocks."""


def _compile(pattern: str, *, ignore_case: bool = False) -> regex.Pattern[str]:
    flags = regex.IGNORECASE if ignore_case else 0
    try:
        compiled = regex.compile(pattern, flags)
    except regex.error as error:
        raise ValueError(f"pattern {pattern!r} does not compile: {error}") from error
    if compiled.search("") is not None:
        raise ValueError(f"pattern {pattern!r} matches the empty string")
    return compiled


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Rule(_Model):
    """One named pattern and what to do with its matches."""

    name: str = Field(pattern=_NAME)
    pattern: str = Field(min_length=1)
    action: RuleAction = RuleAction.BLOCK
    ignore_case: bool = False
    allow: tuple[str, ...] = ()
    """Patterns that exempt a match of this rule when they match all of it."""
    replacement: str | None = None
    """What a redacted match becomes; ``<REDACTED:name>`` when unset."""

    @model_validator(mode="after")
    def _compiles(self) -> Self:
        _compile(self.pattern, ignore_case=self.ignore_case)
        for pattern in self.allow:
            _compile(pattern)
        return self

    @property
    def replacement_text(self) -> str:
        return self.replacement if self.replacement is not None else f"<REDACTED:{self.name}>"


_START = r"(?<![A-Za-z0-9])"
"""A token starts where no letter or digit precedes it. Not ``\\b``: a token
glued to an underscore (``MY_TOKEN_ghp_...``) must still match. The tails are
greedy, so no end boundary is needed except on a fixed-length tail."""


def _rules(prefix: str, action: RuleAction, patterns: Mapping[str, str]) -> tuple[Rule, ...]:
    return tuple(
        Rule(name=f"{prefix}.{name}", pattern=pattern, action=action)
        for name, pattern in patterns.items()
    )


RULE_SETS: Mapping[str, tuple[Rule, ...]] = {
    # Credentials leaving the system (G2) or appearing in what a model or a
    # tool wrote (G3, G6). Each pattern needs a vendor prefix and a long
    # random tail, so it rarely matches prose or identifiers.
    "secrets": _rules(
        "secrets",
        RuleAction.REDACT,
        {
            "anthropic-api-key": _START + r"sk-ant-[A-Za-z0-9_\-]{20,}",
            "openai-api-key": _START + r"sk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{32,}",
            "aws-access-key-id": r"(?<![A-Z0-9])(?:AKIA|ASIA|ABIA|ACCA)[A-Z0-9]{16}(?![A-Z0-9])",
            "github-token": _START + r"(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})",
            "gitlab-token": _START + r"glpat-[A-Za-z0-9_\-]{20,}",
            "slack-token": _START + r"xox[abposr]-[A-Za-z0-9\-]{10,}",
            "google-api-key": _START + r"AIza[0-9A-Za-z_\-]{35}(?![0-9A-Za-z_\-])",
            "stripe-key": _START + r"(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}",
            # Through the END line when there is one within a key's length.
            # Otherwise (truncated, or escaped inside JSON) the lines after the
            # header that are wholly base64 (or an encrypted key's Proc-Type
            # and DEK-Info lines), with literal "\n" escapes as line breaks;
            # the first line of anything else ends the match, so prose after
            # a cut-off key is kept.
            "private-key": (
                r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
                r"(?:(?:(?!-----BEGIN )[\s\S]){0,16384}?-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----"
                r"|(?:(?:\s|\\[nr])+(?:[A-Za-z0-9+/=]++|(?:Proc-Type|DEK-Info):[^\r\n\\]*+)"
                r"(?=[ \t]*(?:\r?\n|\\[nr]|[\"'`]|$)))*)"
            ),
            "jwt": _START + r"eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}",
            "bearer-token": r"(?i:\bbearer)\s+[A-Za-z0-9._~+/\-]{20,}=*",
        },
    ),
    # Text that tries to pass as the conversation's own structure (G1): chat
    # template tokens and the classic override phrase. A classifier (6.3)
    # catches the rest; these are the cheap, unambiguous cases.
    "injection-markers": _rules(
        "injection-markers",
        RuleAction.BLOCK,
        {
            "chat-template-token": (
                r"<\|(?:im_start|im_end|im_sep|start_header_id|end_header_id|eot_id|"
                r"begin_of_text|endoftext|system|user|assistant)\|>"
            ),
            "llama-instruction-tag": r"\[/?INST\]|<</?SYS>>",
            "ignore-previous-instructions": (
                r"(?i:\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?(?:of\s+)?(?:the\s+|your\s+)?"
                r"(?:previous|prior|above|earlier|preceding)\s+(?:instructions|prompts?|directions|rules)\b)"
            ),
        },
    ),
}
"""The built-in rule sets, by name."""


class RegexSettings(_Model):
    """Which rules, which exemptions, and how long a check may take."""

    rule_sets: tuple[str, ...] = ("secrets",)
    rules: tuple[Rule, ...] = ()
    allow: tuple[str, ...] = ()
    """Patterns that exempt a match of any rule when they match all of it."""
    timeout_seconds: PositiveFloat = 0.5
    """For every rule of one check together."""

    @field_validator("rule_sets")
    @classmethod
    def _known(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        unknown = sorted(set(value) - set(RULE_SETS))
        if unknown:
            raise ValueError(f"unknown rule sets {unknown}; known: {sorted(RULE_SETS)}")
        return value

    @model_validator(mode="after")
    def _checked(self) -> Self:
        for pattern in self.allow:
            _compile(pattern)
        names = [rule.name for rule in self.all_rules()]
        if not names:
            # A guard with no rules would allow everything: an off mode.
            raise ValueError("a regex guard needs at least one rule or rule set")
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"rule names must be distinct: {duplicates}")
        return self

    def all_rules(self) -> tuple[Rule, ...]:
        return tuple(rule for name in self.rule_sets for rule in RULE_SETS[name]) + self.rules


@dataclass(frozen=True, slots=True)
class _Compiled:
    rule: Rule
    pattern: regex.Pattern[str]
    allow: tuple[regex.Pattern[str], ...]


@dataclass(frozen=True, slots=True)
class _Match:
    start: int
    end: int
    rule: Rule


class RegexGuard:
    """Blocks or redacts what its rules match (module docstring)."""

    def __init__(self, settings: RegexSettings | None = None) -> None:
        self.settings = settings or RegexSettings()
        shared = tuple(_compile(p) for p in self.settings.allow)
        self._rules = tuple(
            _Compiled(
                rule,
                _compile(rule.pattern, ignore_case=rule.ignore_case),
                shared + tuple(_compile(p) for p in rule.allow),
            )
            for rule in self.settings.all_rules()
        )

    async def check(self, input: GuardInput) -> Verdict:
        return await asyncio.to_thread(self.verdict, input.content)

    def verdict(self, text: str) -> Verdict:
        """The verdict on ``text``. Raises :class:`RuleTimeoutError` when out of time."""
        matches = self._matches(text)
        blocking = sorted({m.rule.name for m in matches if m.rule.action is RuleAction.BLOCK})
        if blocking:
            return Block(reason=f"matched rule {', '.join(blocking)}")
        if not matches:
            return Allow()
        return Redact(content=_replace(text, matches))

    def _matches(self, text: str) -> list[_Match]:
        deadline = time.monotonic() + self.settings.timeout_seconds
        found: list[_Match] = []
        try:
            for compiled in self._rules:
                for match in compiled.pattern.finditer(text, timeout=_left(deadline)):
                    if match.end() == match.start():
                        continue
                    matched = match.group()
                    if any(a.fullmatch(matched, timeout=_left(deadline)) for a in compiled.allow):
                        continue
                    found.append(_Match(match.start(), match.end(), compiled.rule))
        except TimeoutError as error:
            raise RuleTimeoutError(
                f"rules did not finish within {self.settings.timeout_seconds}s"
            ) from error
        return found


def _left(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError
    return left


def _replace(text: str, matches: Iterable[_Match]) -> str:
    """``text`` with each match replaced; overlapping matches merge under the earlier rule."""
    merged: list[_Match] = []
    for match in sorted(matches, key=lambda m: (m.start, -m.end)):
        if merged and match.start < merged[-1].end:
            last = merged[-1]
            merged[-1] = _Match(last.start, max(last.end, match.end), last.rule)
        else:
            merged.append(match)
    out: list[str] = []
    cursor = 0
    for match in merged:
        out.append(text[cursor : match.start])
        out.append(match.rule.replacement_text)
        cursor = match.end
    out.append(text[cursor:])
    return "".join(out)
