# gemma4-toolcall-probe

A single-file probe that measures whether an OpenAI-compatible endpoint returns Gemma 4
tool-call arguments intact.

Gemma 4 writes tool calls in its own notation, and the serving layer converts them into
JSON `tool_calls`. That conversion can damage arguments: stray punctuation on key names,
emptied objects, values collapsed into text. The model has usually written the right call;
the damage happens afterwards. This probe sends synthetic requests straight to a model
host, changes one thing per arm, and counts what comes back.

It runs no tools and sends no real data. Every prompt, tool and value is made up.

## Quick start

```bash
pip install httpx

export PROBE_BASE_URL=https://your-host.example/v1   # the probe posts to /chat/completions
export PROBE_API_KEY=...                             # sent as a bearer token, never printed

# See the plan without making calls
python gemma_toolcall_probe.py --model gemma-4-31b --dry-run

# One suite, 20 calls per arm
python gemma_toolcall_probe.py --model gemma-4-31b --suite keywords --history history

# Everything, with every call recorded
python gemma_toolcall_probe.py --model gemma-4-31b --json run.json
```

The script is one file with one dependency, so it can be piped into a container that
already has network access to the model host:

```bash
kubectl exec -i deploy/<name> -- python - --model gemma-4-31b --suite freeform < gemma_toolcall_probe.py
```

## Run it on Amazon Bedrock

Bedrock names the model `google.gemma-4-31b` and serves it from its OpenAI-compatible
`bedrock-mantle` endpoint. Gemma 4 needs the `/openai/v1` path there; `/v1` is rejected.
Use a Bedrock API key, and change the region if yours is different.

```bash
export PROBE_BASE_URL=https://bedrock-mantle.us-east-1.api.aws/openai/v1
export PROBE_API_KEY=...                             # a Bedrock API key

# Schema keywords against the control: 16 arms, 20 calls each, 320 billable calls
python gemma_toolcall_probe.py --model google.gemma-4-31b --suite keywords --history history
```

For a cheaper check, add `--arms control,minLength` to make 40 calls. See the
[AWS model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-google-gemma-4-31b.html)
for current regions.

## Suites

| Suite | What it changes | What it shows |
| --- | --- | --- |
| `keywords` | Adds one JSON Schema keyword to one parameter of a five-parameter tool. 16 arms, including a control. | Which keywords corrupt the parameter that carries them |
| `freeform` | Declares `query` and `sort` as free-form objects, then as strings holding JSON text | Whether keys the model has to invent survive, and whether JSON text avoids the damage |
| `untyped-array` | Declares `conditions` as an array with untyped items, then as a string holding JSON text | The same, for arrays whose item shape is not declared |
| `return-path` | Sends the same question with native tool calling, then with no `tools` and the call written as JSON text | Whether the damage is in the host's tool-call conversion |

Each arm runs fresh (first user message only) and, where it has a history version, with
history (one earlier call of the same tool and its result). The `untyped-array` arms and
the plain-text `return-path` arm only run fresh. Several faults are much worse with history. A full run of all
suites with both histories is 820 calls at the default 20 samples.

## Reading the output

```
== keywords
no keyword (control)                           history   20/20  (100%)  prompt_tokens 412-412
minLength: 1 on queue                          history    0/20  (  0%)  prompt_tokens 412-412
     20 x wrong:queue              '":"'
```

- **Passes over calls.** A call passes only when every argument is right, checked by the
  probe's own rule for that tool. The tool is never called.
- **Failure kinds.** Each failed call is counted under one kind, with one example value.
- **`prompt_tokens`.** If an arm's count equals the control's, the change never reached
  the model's prompt, so any difference in the result comes from the serving side.

| Kind | Meaning |
| --- | --- |
| `wrong:<param>` | The parameter arrived with the wrong value |
| `empty:<param>` | The parameter arrived as `[]`, `{}`, `""` or `null`. Valid JSON, so a tool would run with missing input |
| `corrupted_key` | A key at any depth is not a plain name, for example `",range"` |
| `collapsed_to_text` | An object parameter arrived as a string |
| `siblings_inside_query` | `size`, `sort` or `from` were written inside `query` |
| `not_json:<param>` | A JSON-text parameter did not parse with a strict `json.loads` |
| `not_text:<param>` | A JSON-text parameter arrived as something other than a string |
| `no_tool_call` | The model answered in text |
| `empty_reply` | No text and no tool call |
| `hit_output_limit` | The reply ended with `finish_reason: length` and the call did not pass |
| `http_<status>` | The host rejected the request |
| `transport_error` | Timeout or connection failure |

The JSON-text arms use a strict parse on purpose. They measure the raw reply, not what a
tolerant decoder could recover.

## Options

| Option | Default | Use |
| --- | --- | --- |
| `--model` | required | Model id as the endpoint names it |
| `--suite` | `all` | Comma list of suites |
| `--arms` | every arm | Comma list of arm keys, for example `control,minLength` |
| `--history` | `both` | `fresh`, `history` or `both` |
| `--samples` | 20 | Calls per arm |
| `--stream` | off | Request a streamed reply |
| `--max-tokens` | 1024 | Output limit per call |
| `--param KEY=JSON` | | Add a body field, for example `--param temperature=0` |
| `--extra-body JSON` | | Merge an object into every request body |
| `--header NAME=VALUE` | | Add a request header |
| `--max-calls` | 1000 | Refuse a larger plan before any call is made |
| `--json FILE` | | Write every call record |
| `--dry-run` | | Print the plan and make no calls |

The exit status is 0 whatever the model returns, and 2 for a usage or configuration error.

## Getting results you can trust

- **Every call carries a unique reference.** Some gateways replay identical requests from
  a cache, which turns twenty repeats into one sample. The probe appends a random
  reference to the last user message of every call.
- **Send what production sends.** If your gateway keys stored context or memory on a user
  or session field, pass the same fields with `--extra-body`. Without them a gateway may
  inject context from earlier probe calls. Check that `prompt_tokens` is what you expect.
- **Probe more than one host.** Running the same arms against a gateway and against the
  provider behind it shows which of the two is responsible.
- **These tools are stand-ins.** They isolate one trigger each. Rates on your own tool
  definitions and system prompt will differ, so confirm a finding with your real request.
- **Twenty calls is a small sample.** Treat 17 of 20 against 20 of 20 as a hint, and 0 of
  20 against 20 of 20 as a result.
- **Calls are sequential** with a short pause. A full run costs up to 820 calls of at most
  1,024 output tokens each.

## What I measured

Gemma 4 31B on Amazon Bedrock. Your results may differ, and the behaviour changed once during
late November 2026 without notice.

### Free-form objects and untyped arrays

Run with this script in us-east-1 on 2 December 2026, 40 calls per arm, not streamed:

| Arm | Fresh | With history |
| --- | --- | --- |
| Free-form objects as declared | 21/40 | 2/40 |
| Free-form objects as JSON text | 16/40 | 40/40 |
| Untyped array as declared | 0/40 | no history version |
| Untyped array as JSON text | 40/40 | no history version |

All 24 failures in the fresh JSON-text arm were the model writing a Lucene-style query such as
`created:[2026-11-01 TO 2026-11-07]` instead of JSON. The text shows no stray punctuation, so
this looks like the model's choice of format, not conversion damage.

```bash
python gemma_toolcall_probe.py --model google.gemma-4-31b --suite freeform,untyped-array --samples 40
```

### Schema keywords

20 calls per arm with history. The paper's figures are from late November 2026. The rerun used
this script in us-east-1 on 2 December 2026, not streamed, with the command in
[Run it on Amazon Bedrock](#run-it-on-amazon-bedrock).

| Arm | Paper | Rerun |
| --- | --- | --- |
| Control | 20/20 | 20/20 |
| `minLength`, `maxLength` on a string | 0/20 | 0/20 |
| `maxItems`, or `minLength` on array items | 0/20, an empty array every time | 0/20, an empty array every time |
| `minItems` | 7/20 | 9/20 |
| `pattern` on a free string | 17/20 | 15/20 |
| `uniqueItems` | Rejected with HTTP 400 | Rejected with HTTP 400 |
| `minimum`, `maximum`, `exclusiveMinimum`, `default`, `format`, date `pattern`, `enum`, `anyOf` with null | 20/20 | 20/20 |

### Earlier free-form and untyped array figures

These are the paper's Bedrock figures from late November 2026. The free-form rows came from a
similar probe, not this script, and count calls whose keys arrived uncorrupted. This script is
stricter: every check for the tool must pass, so the two sets are not directly comparable.

| Arm | Result |
| --- | --- |
| Free-form objects as declared, first question | 0/20 |
| Free-form objects as JSON text, first question | 19/20, later 40/40 |
| Free-form objects as JSON text, follow-up after an earlier call | 20/20 |
| Untyped array as declared, fresh | 0/12 |
| Untyped array as JSON text, fresh | 12/12 |

## Tests

```bash
pip install httpx pytest
pytest
```

The tests are offline. Replies come from `httpx.MockTransport`.

## Licence

MIT. See [LICENSE](LICENSE).
