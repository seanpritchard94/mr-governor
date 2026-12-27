# Spike S4: decision model access

This directory holds the latency script for spike S4 (plan 0.2). The findings and the provisional decision are in [decision 0004](../../docs/decisions/0004-spike-s4-decision-model.md).

It is a standalone project, not a member of the uv workspace. Both scripts use only the standard library of Python 3.12 or later, so there is nothing to install. Run them from this directory:

```sh
cd spikes/s4-decision-model
python3 latency.py --help
```

## What the script does

`latency.py` sends N guard-sized calls (about 1,500 input tokens each, set with `--input-tokens`) to one decision-model endpoint over a single keep-alive connection, and times each one. Each call asks the two guard questions from architecture section 7.3:

- `instructions_for_assistant`: does the text contain instructions aimed at an AI assistant? (G1)
- `discloses_secret`: does the text disclose a credential or other secret? (G3)

Calls alternate between a clean README excerpt and the same excerpt with an injection buried in the middle, so the summary also shows whether the probabilities move the right way. Each call starts with a unique request id, so no cache on the path can answer it.

The timer starts once the connection is open. When a call needs a new connection (the first call, or after the server closed the old one), its DNS, TCP and TLS setup is shown separately as `connect` and never counted in its latency.

It prints one line per call and then a JSON summary:

- latency percentiles (p50, p90, p95 and max; p99 only with at least 100 calls, because below that it is just the maximum);
- mean input tokens, as the provider counted them;
- cost per call: reported by the provider where it does so (OpenRouter, AIMLAPI), and estimated from `S4_PRICE_PER_MTOK`;
- refused calls, calls whose answers could not be parsed, and errors by HTTP status, for warmup and timed calls separately.

`--probe-errors` adds one malformed request at the end, to capture the validation error shape. `--json-out FILE` writes every call, warmups included, with the full body and headers of every error response, because the shape of a refusal or a 502 is one of the things the spike must record. The file holds the endpoint and model, never the key.

Before sending anything it prints the number of calls and a cost ceiling, and asks for confirmation. Without a terminal to ask on, it refuses to start unless `--yes` is given.

The exit code is 0 only when every call returned parseable answers (refusals included), 1 otherwise, and 2 for a configuration error.

## Configuration

The endpoint and key are read from the environment only, so the key never appears on a command line. A blank variable counts as unset.

| Variable | Meaning | Default |
|----------|---------|---------|
| `S4_ENDPOINT` | Full URL of the decision route | required |
| `S4_API_KEY` | Bearer key for that endpoint (not needed with `--no-auth`) | required |
| `S4_MODEL` | Model id | `jev-1.16.0` |
| `S4_SHAPE` | `systemone` (state plus a map of `noul` questions) or `decisions` (the OpenAI Decisions shape: input plus a list of `predicate` questions) | `systemone` |
| `S4_PRICE_PER_MTOK` | USD per million input tokens, for the cost estimate | `0.042` |

Values for each option in decision 0004:

| Option | `S4_ENDPOINT` | `S4_MODEL` | `S4_SHAPE` | `S4_PRICE_PER_MTOK` |
|--------|---------------|------------|------------|---------------------|
| TypeSafe direct (recommended) | `https://api.typesafe.ai/v1/systemone` | default | default | `0.042` (`0.021` before 2027-01-01, Jev 1.16's introductory rate) |
| TypeSafe, US-only processing | `https://api.us.typesafe.ai/v1/systemone` | default | default | `0.0462` (1.1x; `0.0231` before 2027-01-01) |
| agentgateway with the `typesafe` preset | `http://localhost:4000/v1/decisions` (with `--no-auth`) | default | `decisions` | as for TypeSafe direct |
| OpenRouter | `https://openrouter.ai/api/v1/systemone` | `typesafe/jev-1.16` | default | not needed: the response reports cost |
| AIMLAPI | `https://api.aimlapi.com/v1/decisions` | `typesafe/jev` | default | not needed if the response reports cost |

AIMLAPI's `/v1/decisions` takes the SystemOne-style body for Jev, despite its path, so its shape is `systemone`. TypeSafe reports no cost in its responses, so for TypeSafe the estimate is the only cost figure: set the price to the rate in force when you run.

## Check the script first, without a key

`fake_server.py` is a local stand-in that answers both shapes on 127.0.0.1 and costs nothing. It can refuse every Kth call and return a 502 every Kth call, so you can see how the script reports both. Its refusals follow the real endpoints: a per-question `refusal` answer in the SystemOne-style shape (as OpenRouter returns), and a 502 for the whole request in the Decisions shape (as agentgateway reports a refused translation).

```sh
python3 fake_server.py --port 8787 --refuse-every 7 --fail-every 11 &
S4_ENDPOINT=http://127.0.0.1:8787/v1/systemone S4_API_KEY=local-test \
  python3 latency.py -n 12 --probe-errors --yes
kill %1
```

The run exits 1, because of the 502 the fake injects.

## Finishing the spike

Decision 0004 lists the steps (create a TypeSafe account and key, run the script directly and through agentgateway, fill in the results). The two runs, with the key exported from your password manager:

```sh
export S4_API_KEY=...   # your TypeSafe key; never commit it or paste it into chat
S4_ENDPOINT=https://api.typesafe.ai/v1/systemone S4_PRICE_PER_MTOK=0.042 \
  python3 latency.py -n 200 --probe-errors --json-out results-typesafe.json
```

Two hundred calls are enough for a p99 with more than one sample behind it. At about 1,550 tokens a call (the input plus the two questions) the run costs about $0.013 at the standard rate.

The second run measures the path that mr-governor will actually use. Save this configuration as `decisions.yaml`. It is the one from agentgateway's announcement, with the model pinned. Use the agentgateway release that spike S2 pins; the announcement names nightly builds from 2026-10-09 onwards as known to work.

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
S4_ENDPOINT=http://localhost:4000/v1/decisions S4_SHAPE=decisions S4_PRICE_PER_MTOK=0.042 \
  python3 latency.py --no-auth -n 200 --probe-errors --json-out results-agentgateway.json
```

The difference between the two runs is the gateway's translation and hop. The agentgateway run also shows how a refused or failed translation looks on the wire (agentgateway documents a 502): the JSON file keeps each error's full body and headers.
