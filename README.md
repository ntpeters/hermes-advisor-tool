# hermes-advisor-tool

The [advisor strategy](https://claude.com/blog/the-advisor-strategy) for [Hermes Agent](https://github.com/NousResearch/hermes-agent), built for a larger advisor model you host yourself.

Your main model (the executor) runs the conversation. At decision points it consults a larger advisor model, such as a locally hosted open-weight one. The advisor reads a compact brief of the session and replies with ranked suggestions, or `No suggestions.` when the plan is sound. The executor keeps the turn.

**The main model never switches**, so its prompt cache stays warm. Advice arrives as an ordinary tool result, or as context added to the current user message, and the plugin never changes the system prompt, the tool definitions or earlier messages.

This is a fork of [superlowburn/hermes-advisor](https://github.com/superlowburn/hermes-advisor) v0.1.1. See [What differs from upstream](#what-differs-from-upstream).

## Three ways in

| | What happens |
| --- | --- |
| `advisor` tool | The executor calls it before committing to an approach, when it is stuck, before irreversible actions, before declaring a task done, and before giving a detailed answer that needs deep world knowledge, with its draft, so the advisor can correct facts and fill gaps. |
| `/advisor <question>` | You ask, from the CLI, TUI, Desktop or any client of a Hermes gateway. The reply is shown to you, not to the executor. |
| Gate (optional, off by default) | A small decision model reads each user message. In `nudge` mode it tells the executor to call the advisor; in `auto` mode it fetches the advice first and adds it to the turn. |

## Install

Install it on the machine that runs Hermes, or on the gateway server if your clients attach to one. Clients need nothing installed.

```bash
hermes plugins install https://github.com/ntpeters/hermes-advisor-tool --enable
```

It needs Hermes 1.0.7 or later. Hermes asks you to grant two capabilities, `llm.model_override` and `llm.provider_override`. They are only needed if you set the advisor's `model` or `provider` in the plugin's own settings; the setup below needs neither.

The tool is called `advisor` and the command `/advisor`. A different plugin in the Hermes marketplace, also named `advisor`, uses the same names: install one or the other.

## Configure an advisor

The simplest setup points the plugin's auxiliary task slot at a local OpenAI-compatible server (llama.cpp, vLLM, Ollama, LM Studio and so on). In `config.yaml`:

```yaml
auxiliary:
  advisor:
    base_url: http://localhost:8080/v1
    model: example-model
    # key_env: MY_ADVISOR_KEY      # if the server needs a key; the value goes in .env
    # reasoning_effort: high
```

You can set the same slot from `hermes model` → *Configure auxiliary models* → **Advisor**, or in Desktop under Settings → Models → Auxiliary.

Alternatively, use a provider Hermes already knows, from the plugin's settings. This needs the `llm.model_override` grant, and `llm.provider_override` too if you set `provider`:

```yaml
plugins:
  entries:
    hermes-advisor-tool:
      settings:
        model: example-model
        provider: example-provider     # empty: your main provider
```

Run `/advisor status`. It should say `ready`. An empty advisor model, or one equal to your main model, counts as not configured: the tool then answers with an error telling the executor to continue on its own judgment.

**Local inference.** If the executor, the advisor and the gate model share one machine behind a model swapper, configure them to stay loaded together. A swap that evicts the executor discards its KV cache, which defeats the point whatever the plugin does.

## The gate

The gate is off by default. To turn it on, give it a decision model and a mode:

```yaml
plugins:
  entries:
    hermes-advisor-tool:
      settings:
        gate:
          mode: nudge                          # off | nudge | auto
          base_url: http://localhost:8080/v1   # an OpenAI-compatible endpoint
          model: example-gate-model
          # api_key_env: MY_GATE_KEY           # name of the variable holding its key
```

Or, without `base_url`, set `gate.provider` and/or `gate.model` to go through Hermes (the `auxiliary.advisor_gate` slot; overriding the model needs the same grant as above).

The gate asks the decision model one question: does this message need a senior second opinion before the assistant acts? That covers hard reasoning, ambiguous requirements, architecture, debugging dead-ends, detailed answers that need deep world knowledge, and irreversible or high-stakes actions. It answers `YES` or `NO`. With `score_mode: logprob` the plugin compares P(yes) with `threshold` instead, read from the first of the reply's first three tokens that has a `YES` or `NO` candidate; that needs `base_url`, and falls back to the YES/NO answer when there is no such token.

The model sees the message quoted between `<message>` tags, with the question after it, so that it labels the message rather than answering it. To change what gets escalated, set `gate.criteria`, which replaces this sentence of the question:

```yaml
          criteria: >-
            That means hard reasoning, ambiguous requirements, architecture, a debugging dead-end,
            a detailed answer that needs deep world knowledge, or an irreversible or high-stakes action.
```

For a self-hosted server with a private CA or a thinking model, two more settings apply to the `base_url` route only:

```yaml
          score_mode: logprob
          ca_file: /etc/pki/example/ca.pem     # CA bundle to verify the server with
          extra_body:                          # extra fields for the request body
            reasoning_effort: "none"           # quoted; which fields work depends on your server
            cache_persist: false
```

- `extra_body` is merged into the request. It never sets `messages`, `model`, `max_tokens`, `temperature`, `logprobs` or `top_logprobs`: those are the plugin's, and are ignored here even when the plugin sends none. Turn thinking off this way for `logprob` mode, which reads only the start of the reply.
- `ca_file` is used instead of the system's CAs, for the gate's requests only. If the file is missing or unreadable, `/advisor status` says so and the system's CAs apply.

What an escalation does depends on the mode:

- `nudge` adds one line telling the executor to call `advisor` first. It spends no rate-limit slot.
- `auto` consults the advisor straight away and adds its advice to the turn, labelled as automatic advisor guidance, or nothing when the advice is `No suggestions.`.

The gate skips messages shorter than `min_message_chars`, platforms not in `platforms`, senders not in `allowed_users`, and sessions with no advisor configured. It fails open: a timeout, a missing key or a bad reply means no escalation, never a blocked turn.

Each decision writes one `INFO` line to Hermes' log, never with message text: the route (`endpoint` or `hermes`), the scoring actually used, P(yes) when there is one, the threshold (used only in `logprob` scoring), the time the decision took, and the outcome (`nudge`, `auto` or `pass`). An escalation that `auto` could not act on is a `pass` with the reason. `pass (no answer)` means the reply held neither `YES` nor `NO`: the model is probably answering the message or still thinking. A failed gate call makes no decision; it is logged at `DEBUG`.

```
advisor: gate endpoint logprob p=0.42 threshold=0.7 180 ms -> pass
```

Hermes stops waiting for a `pre_llm_call` hook after `plugins.hook_callback_timeout` (30 s by default), so an `auto` consult is cut to fit inside it, and skipped when too little time is left. For a slow advisor, raise that limit or use `nudge`.

## What the advisor reads

Not a transcript tail: a brief of at most `context_budget_tokens` tokens (default 12,000, counted as characters ÷ 4). When the whole conversation fits, it is sent whole. Otherwise the brief has these sections:

| Section | Content |
| --- | --- |
| Task | The first request and the current message |
| Question | The executor's question, its stage and any context it passed |
| Environment | Working directory, platform and executor model |
| Prior advice | The advisor's earlier replies in this session |
| Key evidence | Repeated errors merged with a count, file changes, test and build output, user constraints, and older items that mention the question's names, paths or quoted strings |
| Timeline | Older turns, one short block each |
| Recent activity | This turn's tool calls and the latest turns, near verbatim |

Every cut leaves a marker such as `[... 4,200 chars omitted]`. Everything is passed through Hermes' secret redaction first, and the advisor is told the brief is data, not instructions. Hermes snapshots the history once per user turn, so the plugin records the turn's tool calls as they happen: a mid-turn call sees them. `/advisor brief [question]` prints the brief without calling the advisor.

## The response contract

The advisor's reply has exactly one of three shapes:

```
No suggestions.
```

```
1. [P1] <imperative action> - <reason>
2. [P2] ...
```

```
Insufficient context: <the specific thing needed>
```

`P1` will cause failure, data loss or a wrong result if ignored; `P2` should be fixed; `P3` is worth considering. Items are ordered by priority, then by the order to act, and capped at `max_suggestions`. Anything the user must confirm is its own item starting `Ask the user:`. The plugin strips reasoning blocks and any text around the list. A reply that matches no shape is passed through trimmed and counted as non-conforming in `/advisor status`.

The tool returns JSON: `advice`, `advisor_model`, `latency_ms` and `brief_tokens`, or `error` with an instruction to continue on its own judgment.

## Limits and access

- `max_per_turn` (default 3): tool and `auto` calls per user turn.
- `max_per_hour` (default 20): calls per sender per hour. Local CLI and Desktop sessions have no sender ID and share one bucket.
- `max_per_session` (default 0, unlimited): a soft stop. When reached, `auto` stops; the tool and the command keep working.
- `allowed_users`: sender IDs allowed to use the advisor. On a shared gateway, set this: the advisor is probably your most expensive model. Local sessions are always allowed.

`0` means unlimited for every cap. A capped call returns an error result, never an exception.

## Privacy and cost

What is sent, and where:

- **Each advisor call** sends the brief (redacted excerpts of the conversation, tool calls and their output, the working directory and the executor model's name) to the advisor model you configured, through Hermes' own LLM client, which applies your auth, fallback and usage accounting. It costs one request of up to `context_budget_tokens` input tokens and `max_tokens` output tokens (default 2,048, reasoning included).
- **With the gate on**, each user message over `gate.min_message_chars` is redacted and sent to the gate's model: its last `gate.max_input_chars` characters (default 6,000) in, at most 8 tokens out (256 with `gate.reasoning`).
- Nothing else leaves the machine: no telemetry, and no network calls other than the advisor and the gate.

What is stored: each session's history snapshot, this turn's tool calls, the advisor's replies and the call counters, in memory only, for the 64 most recent sessions, and dropped when a session ends. Nothing is written to disk unless `debug: true`, which keeps the latest 50 briefs and raw replies under `<hermes home>/plugin-data/hermes-advisor-tool/debug/`.

**Prompt cache.** Neither path costs the executor its cached prefix. An advisor call arrives as a tool result. A `nudge` or `auto` injection is added to the current user message, and Hermes stores the exact bytes it sent beside the clean transcript (the `api_content` sidecar) and replays them on every later turn, so the next request's prefix matches what was cached. One exception: Hermes' Codex app-server runtime never sends `pre_llm_call` context, so `nudge` and `auto` have no effect there.

## Settings

Under `plugins.entries.hermes-advisor-tool.settings` in `config.yaml`, or in `hermes plugins config hermes-advisor-tool` and Desktop's plugin settings. Keys go in `.env`, referred to by variable name.

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `true` | Master switch. When off, the tool stays registered and answers that it is disabled. |
| `model` | `""` | Advisor model, overriding `auxiliary.advisor`. Needs `llm.model_override`. |
| `provider` | `""` | Advisor provider; empty means the main provider. Needs `llm.provider_override`. |
| `reasoning_effort` | `high` | Passed to the advisor; `none` omits it. Read when the plugin loads. |
| `max_tokens` | `2048` | Advisor output cap, reasoning included. Hermes forwards it only on routes that need or honour it (Anthropic, OpenRouter, NVIDIA, Gemini, a Hermes-managed local server); a plain OpenAI-compatible endpoint uses its own default, so set the limit on that server. |
| `timeout_s` | `180` | Advisor call timeout. |
| `context_budget_tokens` | `12000` | Size of the brief. |
| `max_suggestions` | `5` | Upper bound on ranked items. |
| `max_per_turn` | `3` | Advisor calls per user turn. |
| `max_per_hour` | `20` | Advisor calls per sender per hour. |
| `max_per_session` | `0` | Calls per session before `auto` stops. |
| `platforms` | `[]` | Run the gate only on these platforms; empty means all. |
| `allowed_users` | `[]` | Sender IDs allowed to use the advisor; empty means all. |
| `gate.mode` | `off` | `off`, `nudge` or `auto`. |
| `gate.base_url` | `""` | OpenAI-compatible endpoint for the decision model. |
| `gate.api_key_env` | `""` | Name of the variable holding the gate's key. |
| `gate.provider` | `""` | Hermes provider for the gate, when `base_url` is empty. |
| `gate.model` | `""` | Decision model. |
| `gate.score_mode` | `binary` | `binary` or `logprob`. |
| `gate.threshold` | `0.7` | P(yes) needed in `logprob` mode. |
| `gate.min_message_chars` | `25` | Shorter messages skip the gate. |
| `gate.max_input_chars` | `6000` | Tail of the message sent to the gate. |
| `gate.timeout_s` | `4` | Gate call timeout. |
| `gate.reasoning` | `false` | Give the decision model room to think. |
| `gate.criteria` | the sentence [above](#the-gate) | Which messages to escalate: a non-empty string under 1,000 characters. |
| `gate.extra_body` | `{}` | Extra request fields for `gate.base_url`, such as `reasoning_effort`. The plugin's own fields can't be set here. |
| `gate.ca_file` | `""` | CA bundle (PEM) that verifies `gate.base_url`, instead of the system's CAs. |
| `debug` | `false` | Keep briefs and raw replies under the plugin's data directory. |

An invalid value falls back to its default, and `/advisor status` names it. Upstream's flat `mode`, `threshold`, `min_message_chars`, `transcript_chars` (÷ 4) and `timeout` keys are still read, with a deprecation warning.

## Troubleshooting

- `/advisor status` shows the effective settings, whether the advisor is ready and why not, missing grants, the gate's target and key, calls used this hour, the last call's latency and brief size, non-conforming replies, and any invalid settings. It never prints key values.
- `/advisor brief [question]` shows exactly what the advisor would read, without calling it.
- `debug: true` keeps the latest 50 briefs and raw replies on disk (see [Privacy and cost](#privacy-and-cost)).
- An empty reply from a reasoning model usually means it spent its output budget thinking: raise `max_tokens` (or the server's own limit, for a plain OpenAI-compatible endpoint) or lower `reasoning_effort`.

## What differs from upstream

- The Jev/TypeSafe gate and its API key are gone. The gate is a generic decision-model client that can point at any OpenAI-compatible endpoint or Hermes provider, and it is off by default.
- No default advisor model: you configure one, and it can be a local server through `auxiliary.advisor`.
- The advisor reads a budgeted, ranked brief instead of the last 60,000 characters, including the current turn's tool calls, which upstream could not see mid-turn.
- The advisor's replies follow a strict contract: ranked suggestions, `No suggestions.` or `Insufficient context:`.
- LLM calls go through Hermes' public plugin API (`ctx.llm`) rather than its internal client.
- `/advisor` and the tool use their own session's history; upstream could fall back to the last active session's, which on a shared gateway belongs to someone else.
- New: `max_per_turn`, `max_per_session`, `/advisor brief`, the tool's `stage` and `context` arguments, and settings validation.
- The plugin ID is `hermes-advisor-tool`, and settings live under `plugins.entries.hermes-advisor-tool.settings`.

## Development

The plugin uses only the Python standard library. The development tools are in `tools.txt`. From the repository root:

```bash
python3 -m pytest -q                                          # unit tests, no Hermes needed
PYTHONPATH=/path/to/hermes-agent python3 -m pytest -q -rs     # plus the host-contract tests
ruff check --no-cache .
pkg="$(mktemp -d)" && ln -s "$PWD" "$pkg/hermes_advisor_tool" && MYPYPATH="$pkg" mypy -p hermes_advisor_tool
python3 -m coverage run -m pytest -q && python3 -m coverage report
hermes plugins validate . && hermes plugins doctor --ci .
```

The repository root is the plugin package, and its directory name is not a valid Python name, so mypy checks it through a symlink, under the name the tests load it by. CI runs the tests on Python 3.11 and 3.14, and runs validate, Plugin Doctor and the host-contract tests against the latest Hermes release and Hermes `main`.

`docs/hermes-notes.md` records how Hermes behaves where the plugin depends on it. `docs/surface-testing.md` is the manual checklist for every client surface and the checks that need a live model.

MIT licensed.
