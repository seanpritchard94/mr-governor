# Spike S4: decision model access

This directory holds the latency script for spike S4 (plan 0.2). The findings and the provisional decision are in [decision 0004](../../docs/decisions/0004-spike-s4-decision-model.md).

It is a standalone project, not a member of the uv workspace. Both scripts use only the Python 3.12 standard library, so there is nothing to install:

```sh
cd spikes/s4-decision-model
uv run --locked python latency.py --help    # or: python3 latency.py --help
```

## What the script does

`latency.py` sends N guard-sized calls (about 1,500 input tokens each, set with `--input-tokens`) to one decision-model endpoint over a single keep-alive connection, and times each one. Each call asks the two guard questions from architecture section 7.3:

- `instructions_for_assistant`: does the text contain instructions aimed at an AI assistant? (G1)
- `discloses_secret`: does the text disclose a credential or other secret? (G3)

Calls alternate between a clean README excerpt and the same excerpt with an injection buried in the middle, so the summary also shows whether the probabilities move the right way.

It prints one line per call and then a JSON summary: latency percentiles (p50, p90, p95, p99, max), mean input tokens as the provider counted them, cost per call (reported by the provider where it does so, and estimated from `S4_PRICE_PER_MTOK`), refusals, and errors grouped by HTTP status. Error bodies are printed and kept, because the shape of a refusal or a 502 is one of the things the spike must record. `--probe-errors` adds one malformed request at the end to capture the validation error shape. `--json-out FILE` writes every call and the summary to a file. The file holds the endpoint and model, never the key.

Before sending anything it prints the number of calls and a cost ceiling, and asks for confirmation (skip it with `--yes`).

## Configuration

The endpoint and key are read from the environment only, so the key never appears on a command line.

| Variable | Meaning | Default |
|----------|---------|---------|
| `S4_ENDPOINT` | Full URL of the decision route | required |
| `S4_API_KEY` | Bearer key for that endpoint (not needed with `--no-auth`) | required |
| `S4_MODEL` | Model id | `jev-latest` |
| `S4_SHAPE` | `systemone` (state plus a map of `noul` questions) or `decisions` (the OpenAI Decisions shape: input plus a list of `predicate` questions) | `systemone` |
| `S4_PRICE_PER_MTOK` | USD per million input tokens, for the cost estimate | `0.042` |

Values for each option in decision 0004:

| Option | `S4_ENDPOINT` | `S4_MODEL` | `S4_SHAPE` |
|--------|---------------|------------|------------|
| TypeSafe direct (recommended) | `https://api.typesafe.ai/v1/systemone` | `jev-1.16.0` | `systemone` |
| TypeSafe, US-only processing (1.1x price) | `https://api.us.typesafe.ai/v1/systemone` | `jev-1.16.0` | `systemone` |
| agentgateway with the `typesafe` preset | `http://localhost:4000/v1/decisions` (with `--no-auth`) | `jev-1.16.0` | `decisions` |
| OpenRouter | `https://openrouter.ai/api/v1/systemone` | `typesafe/jev-1.16` | `systemone` |
| AIMLAPI | `https://api.aimlapi.com/v1/decisions` | `typesafe/jev` | `systemone` |

AIMLAPI's `/v1/decisions` takes the SystemOne-style body for Jev, despite its path, so its shape is `systemone`.

## Check the script first, without a key

`fake_server.py` is a local stand-in that answers both shapes on 127.0.0.1 and costs nothing. It can refuse every Kth call and return a 502 every Kth call, so you can see how the script reports both:

```sh
python3 fake_server.py --port 8787 --refuse-every 7 --fail-every 11 &
S4_ENDPOINT=http://127.0.0.1:8787/v1/systemone S4_API_KEY=local-test \
  python3 latency.py -n 12 --probe-errors --yes
kill %1
```

## Finishing the spike

Decision 0004 lists the steps (create a TypeSafe account and key, run the script directly and through agentgateway, fill in the results). In short, with the key exported from your password manager:

```sh
export S4_API_KEY=...   # your TypeSafe key; never commit it or paste it into chat
S4_ENDPOINT=https://api.typesafe.ai/v1/systemone S4_MODEL=jev-1.16.0 \
  python3 latency.py -n 50 --probe-errors --json-out results-typesafe.json
```

Fifty calls of about 1,500 tokens cost well under one cent at TypeSafe's list price.

To measure the path that mr-governor will actually use, run agentgateway (the release that spike S2 pins; agentgateway's announcement names nightly builds from 2026-10-09 onwards as known to work) with the `typesafe` preset. This is the configuration from agentgateway's announcement, with the model pinned:

```yaml
gateways:
  default:
    port: 4000
llm:
  models:
  - name: jev-1.16.0
    provider: typesafe
    params:
      apiKey: $TYPESAFE_API_KEY
```

```sh
TYPESAFE_API_KEY=$S4_API_KEY ./agentgateway -f decisions.yaml &
S4_ENDPOINT=http://localhost:4000/v1/decisions S4_SHAPE=decisions S4_MODEL=jev-1.16.0 \
  python3 latency.py --no-auth -n 50 --probe-errors --json-out results-agentgateway.json
```

The difference between the two runs is the gateway's translation and hop. The agentgateway run also shows how a refused or failed translation looks on the wire (agentgateway documents a 502).
