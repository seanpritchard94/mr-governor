# governor-guard-rules

Two deterministic guards, `size-limit` and `regex`: the cheap first links of every guard chain. No model, no network, and the same verdict for the same content every time, so they catch the unambiguous cases (an oversized item, an API key, a chat template token) before slower guards run.

## Where it fits

- **Layer:** adapter. Both guards implement the `Guard` port (`governor_core.ports.guard`), which returns `Allow`, `Redact` or `Block` for one piece of content at a guard point (G1 to G7, see [architecture section 7.6](../../docs/design/reference-architecture.md#76-guardrails)).
- **Runs in:** guard-service, as links of the chains in `GOVERNOR_CHAINS`. The gateway's hooks call guard-service for every model call and tool call, and memory-service and the engine call it at G5 and G6.
- **Calls:** nothing.

How the compose stack (`infra/compose/compose.yaml`) uses them, as of [decision record 0028](../../docs/decisions/0028-shadow-mode-and-enforcement.md). "Enforce" means the verdict is acted on; "shadow" means it is only recorded.

| Point | `size-limit` `max_chars` | `regex` rule sets | Mode |
|-------|--------------------------|-------------------|------|
| G1 (inbound context) | 200,000 | `injection-markers` | enforce |
| G2 (model request) | 200,000 | `secrets` | enforce |
| G3 (model response) | 100,000 | `secrets` | shadow |
| G5 (memory write) | 16,000 | `injection-markers`, `secrets` | shadow |
| G6 (final output) | 200,000 | `secrets` | shadow |

## Using it

Entry points: group `governor.guard`, names `size-limit` and `regex`. Each is a link in guard-service's `GOVERNOR_CHAINS`:

```json
{"g2": [
  {"name": "size", "guard": {"adapter": "size-limit", "options": {"max_chars": 200000}}, "mode": "enforce"},
  {"name": "secrets", "guard": {"adapter": "regex", "options": {"rule_sets": ["secrets"]}}, "mode": "enforce"}
]}
```

### `size-limit`

Blocks content longer than `max_chars` characters (code points). `max_chars` is required, with no default: each point sets its own. It goes first, so an oversized item never spends the request's latency budget in the slower links. It bounds one item as the caller cuts them (in guard-service, a webhook fragment or one string of a tool call or result), not a whole result; many small strings are bounded by the request's latency budget instead, which fails closed.

### `regex`

Named rules, each a pattern with an action:

- **`block`**: any match blocks the content. The reason names the rules that matched, never the matched text (a reason reaches logs and the gateway's client, and the match may be the secret).
- **`redact`**: each match becomes the rule's `replacement` (`<REDACTED:rule-name>` by default). Overlapping matches merge, so no part of either survives. A block wins over every redaction.

Built-in rule sets, chosen by name in `rule_sets` (default `["secrets"]`):

| Set | Action | Matches |
|-----|--------|---------|
| `secrets` | redact | Anthropic, OpenAI, AWS access key ids, GitHub, GitLab, Slack, Google and Stripe keys, PEM private keys, JWTs, bearer tokens |
| `injection-markers` | block | chat template tokens (`<\|im_start\|>`, `<\|eot_id\|>` and the like), Llama's `[INST]` and `<<SYS>>`, and "ignore all previous instructions" with its common variants |

Options (`RegexSettings`, unknown keys rejected):

- `rule_sets`: built-in sets by name. An unknown name stops start-up.
- `rules`: your own rules. Each has `name` (lowercase, dots and dashes allowed), `pattern`, `action` (`block` by default), `ignore_case`, `allow` and `replacement`. Names must be distinct across all rules.
- `allow`: patterns that exempt a match of any rule when they match all of it (a test fixture's fake key, a known host). A rule's own `allow` applies to that rule only. An allowlist only narrows rules; it can never make the guard block or redact more.
- `timeout_seconds` (0.5): shared by every rule of one check.

```json
{"adapter": "regex", "options": {
  "rule_sets": ["secrets", "injection-markers"],
  "rules": [{"name": "internal-host", "pattern": "\\b[a-z0-9-]+\\.corp\\.example\\b", "action": "redact"}],
  "allow": ["sk-ant-test-0+"]
}}
```

**Bounded time.** Patterns run on the [`regex`](https://pypi.org/project/regex/) engine, which takes a timeout, in a worker thread. A check that runs out raises `RuleTimeoutError`, which the chain turns into a block that it does not cache.

**Checked at start.** A pattern that does not compile, a pattern that matches the empty string, or a guard with no rules at all (which would allow everything, an "off" mode) stops the guard from loading.

## Extension points

- **Your own rules** go in `rules` and `allow`, with no code. This is the usual way to add a deployment's secrets or internal hostnames.
- **A new built-in rule set** is an entry in `RULE_SETS` in `governor_guard_rules/rules.py`; add a test in `tests/unit/test_regex.py` that the run's ordinary text still passes.
- **Another deterministic guard** is a sibling class with `async check(input: GuardInput) -> Verdict`, added to this package's `[project.entry-points."governor.guard"]` (or a package of its own) and to `tests/contract/test_guard_contract.py`, so it passes `governor_testkit.contracts.guard.GuardContract`.

## Tests

```sh
uv run pytest adapters/guard-rules/tests
```

- `tests/contract/` runs the `GuardContract` suite on both guards.
- `tests/unit/` checks every built-in rule against a run's ordinary text, allowlists, merges, timeouts, start-up validation and the entry points.

## Learn more

- [Decision record 0020](../../docs/decisions/0020-deterministic-guards.md): the deterministic guards and the reference chains.
- [Decision record 0028](../../docs/decisions/0028-shadow-mode-and-enforcement.md): which links enforce.
- [guard-service's README](../../services/guard-service/README.md): how chains run, the verdict cache and the latency budget.
