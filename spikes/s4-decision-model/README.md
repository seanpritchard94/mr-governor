# Spike S4: decision model access

This directory holds the latency script for spike S4 (plan 0.2). The findings, the measurements and the decision are in [decision 0004](../../docs/decisions/0004-spike-s4-decision-model.md).

It is a standalone project, not a member of the uv workspace. Both scripts use only the standard library of Python 3.12 or later, so there is nothing to install. Run them from this directory:

```sh
cd spikes/s4-decision-model
python3 latency.py --help
```

On macOS, python.org's installers ship Python without a certificate store. If HTTPS calls fail with `CERTIFICATE_VERIFY_FAILED` (reported as `transport` errors), run `Install Certificates.command` from that Python's Applications folder, or point `SSL_CERT_FILE` at a CA bundle. The fake-server check below uses plain HTTP, so it does not catch this.

## What the script does

`latency.py` sends N guard-sized calls (about 1,500 input tokens each, set with `--input-tokens`) to one decision-model endpoint over a single keep-alive connection, and times each one. Each call asks the two guard questions from architecture section 7.3:

- `instructions_for_assistant`: does the text contain instructions aimed at an AI assistant? (G1)
- `discloses_secret`: does the text disclose a credential or other secret? (G3)

Calls alternate between a clean README excerpt and the same excerpt with an injection buried in the middle, so the summary also shows whether the probabilities move the right way. Each call starts with a unique request id, so no cache on the path can answer it.

The timer starts once the connection is open. When a call needs a new connection (the first call, or after the server closed the old one), its DNS, TCP and TLS setup is shown separately as `connect` and never counted in its latency. If a reused connection fails within 100 ms of sending, the server had closed it while idle: the call is retried once on a fresh connection and counted in `retried_calls`. A slower failure is reported as an error, not retried.

It prints one line per call and then a JSON summary:

- `latency_ms`: percentiles over successful calls (p50, p90, p95 and max; p99 only with at least 100 calls, because below that it is just the maximum);
- `latency_ms_all_calls`, when some calls failed: the same over every timed call that reached the endpoint, failures included (a call that timed out counts as its timeout, a lower bound). Set timeouts from this one, because refusals, upstream errors and timeouts take time too. A call that failed while connecting (refused, DNS, TLS) never reached the endpoint, has no latency, and shows only in `error_kinds`, as `transport while connecting: ...`;
- mean input tokens, as the provider counted them;
- cost per call: reported by the provider where it does so (OpenRouter, AIMLAPI), and estimated from `S4_PRICE_PER_MTOK`;
- `refused_calls` (a refusal answer inside a 200) and `unparsed_calls` (a JSON 200 whose answers could not be read);
- `error_kinds`: failed calls counted by status plus the error's message (the body's `error`, `detail` or `message` field, with an error object's `type` and `code`; else the raw body), so that different 502s count apart. A 200 whose body is not a JSON object counts here as an error;
- `warmup_error_kinds` and `warmup_unparsed_calls`, counted separately from the timed calls.

Through agentgateway (the Decisions shape) an upstream answer the gateway cannot translate (a `refusal` among them) comes back as a `text/plain` 502 `failed to process LLM response`, not as a refusal answer, so `refused_calls` stays 0 for that run. Jev itself never refuses. An upstream 502 passes through with the upstream's own body; `error_kinds` counts the two apart.

`--probe-errors` adds one malformed request at the end, to capture the validation error shape. `--json-out FILE` writes every call, warmups included. It keeps the full body and headers (in order, repeats kept) of every error, the full body of every refused or unparsed 200, and the body of the first call as a sample of a normal answer, because the shape of an answer, a refusal or a 502 is one of the things the spike must record. The file is opened for writing (without truncating it) before any call is sent, so a bad path fails at once. The file holds the endpoint and model, never the key, but it does hold response headers, so it stays local: `.gitignore` here ignores `results-*.json`, and the `agentgateway` binary and `decisions.yaml` from the finishing steps.

Before sending anything it prints the number of calls and a cost ceiling, and asks for confirmation. Without a terminal to ask on, it refuses to start unless `--yes` is given.

The exit code is 0 only when every call, warmups included, got a 200 with parseable answers (refusal answers count as parseable) and the run was not interrupted; 1 otherwise; and 2 for a configuration error, which is reported before any call is sent. A run through agentgateway that meets an untranslatable answer therefore exits 1.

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
| TypeSafe direct (recommended) | `https://api.typesafe.ai/v1/systemone` | default | default | `0.042` |
| TypeSafe, US-only processing | `https://api.us.typesafe.ai/v1/systemone` | default | default | `0.0462` (1.1x) |
| agentgateway with the `typesafe` preset | `http://localhost:4000/v1/decisions` (with `--no-auth`) | default | `decisions` | as for TypeSafe direct |
| OpenRouter | `https://openrouter.ai/api/v1/systemone` | `typesafe/jev-1.16` | default | not needed: the response reports cost |
| AIMLAPI | `https://api.aimlapi.com/v1/decisions` | `typesafe/jev` | default | not needed if the response reports cost |

AIMLAPI's `/v1/decisions` takes the SystemOne-style body for Jev, despite its path, so its shape is `systemone`. TypeSafe reports no cost in its responses, so for TypeSafe the estimate is the only cost figure. The prices above are the standard rates, which the record's cost figures use; leave them as they are even while Jev 1.16's introductory rate lasts.

## Check the script first, without a key

`fake_server.py` is a local stand-in that answers both shapes on 127.0.0.1 and costs nothing. It can refuse every Kth call and return a 502 every Kth call, so you can see how the script reports both. Its refusals follow the real endpoints: a per-question `refusal` answer in the SystemOne-style shape (as OpenRouter returns), and a `text/plain` 502 for the whole request in the Decisions shape (as agentgateway v1.8.1 answers when it cannot translate an upstream answer).

```sh
python3 fake_server.py --port 8787 --refuse-every 7 --fail-every 11 &
FAKE_PID=$!
sleep 1
S4_ENDPOINT=http://127.0.0.1:8787/v1/systemone S4_API_KEY=local-test \
  python3 latency.py -n 12 --probe-errors --yes
kill "$FAKE_PID"
```

The `sleep` gives the fake time to start listening. The run exits 1, because of the 502 the fake injects. The shell blocks in this file carry no comments, because interactive zsh (macOS's default shell) passes a trailing `# ...` to the command as arguments.

## Finishing the spike

Decision 0004 records how the spike was finished on 2026-12-28 and the results. The steps below repeat the runs, for example after an agentgateway upgrade. The cost estimate uses TypeSafe's standard rate, $0.042 per million input tokens (the default), which is the rate the record's cost figures use, even for a run made while Jev 1.16's introductory $0.021 lasts (until 2026-12-31).

Export the key from your password manager (never commit it or paste it into chat), then run:

```sh
export S4_API_KEY=...
S4_ENDPOINT=https://api.typesafe.ai/v1/systemone S4_MODEL=jev-1.16.0 \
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
GATEWAY_PID=$!
sleep 2
S4_ENDPOINT=http://localhost:4000/v1/decisions S4_SHAPE=decisions S4_MODEL=jev-1.16.0 \
  python3 latency.py --no-auth -n 200 --probe-errors --json-out results-agentgateway.json
kill "$GATEWAY_PID"
```

The last line stops the gateway. Do not leave it running: it spends your key for anyone who can reach port 4000.

The difference between the two runs is the gateway's translation and hop. The agentgateway run also shows how a refused or failed translation looks on the wire (agentgateway documents a 502): `error_kinds` separates the different 502 bodies, and the JSON file keeps each one in full with its headers.
