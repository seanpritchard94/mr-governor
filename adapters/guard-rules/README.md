# governor-guard-rules

Deterministic `Guard` adapters (architecture 7.6, plan 6.2): the cheap first links of every guard chain. No model, no network, and the same verdict for the same content every time. Entry points `governor.guard: regex` and `governor.guard: size-limit`.

## `size-limit`

Blocks content longer than `max_chars` characters (required; no default, each point sets its own). It goes first, so an oversized item never spends the request's latency budget in the slower links. It bounds one item as the caller cuts them (in guard-service, a webhook fragment or one string of a tool call or result), not a whole result; many small strings are bounded by the request's latency budget instead, which fails closed.

## `regex`

Named rules, each a pattern with an action:

- **`block`**: any match blocks the content. The reason names the rules that matched, never the matched text (a reason reaches logs and the gateway's client, and the match may be the secret).
- **`redact`**: each match becomes the rule's `replacement` (`<REDACTED:rule-name>` by default). Overlapping matches merge. A block wins over every redaction.

Built-in rule sets, chosen by name in `rule_sets` (default `["secrets"]`):

| Set | Action | Matches |
|-----|--------|---------|
| `secrets` | redact | Anthropic, OpenAI, AWS access key ids, GitHub, GitLab, Slack, Google and Stripe keys, PEM private keys, JWTs, bearer tokens |
| `injection-markers` | block | chat template tokens (`<\|im_start\|>`, `<\|eot_id\|>` and the like), Llama's `[INST]` and `<<SYS>>`, and "ignore all previous instructions" with its common variants |

**Allowlists.** `allow` (for every rule) and a rule's own `allow` hold patterns that exempt a match when they match all of it: a test fixture's fake key, a known host. An allowlist only narrows rules.

**Bounded time.** Patterns run on the [`regex`](https://pypi.org/project/regex/) engine with `timeout_seconds` (0.5) shared by every rule of one check, in a worker thread. A check that runs out raises `RuleTimeoutError`, which the chain turns into a block that it does not cache. A pattern that does not compile or that matches the empty string stops the guard at start.

```json
{"adapter": "regex", "options": {
  "rule_sets": ["secrets", "injection-markers"],
  "rules": [{"name": "internal-host", "pattern": "\\b[a-z0-9-]+\\.corp\\.example\\b", "action": "redact"}],
  "allow": ["sk-ant-test-0+"]
}}
```

Where the reference stack uses them is in guard-service's README.

Tests: `tests/contract/` runs the `Guard` contract suite on both guards; `tests/unit/` checks every built-in rule against a run's ordinary text, allowlists, merges, timeouts and the entry points.
