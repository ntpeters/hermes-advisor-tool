# Surface testing

The unit tests cover the plugin's logic with a fake Hermes. This checklist covers what only a
live Hermes can show: every client surface, a remote gateway, and the executor's prompt cache.
Run it before a release and record the date, Hermes version and results at the end.

**Status: not run yet.** It needs a configured advisor model and a second machine.

## Setup

1. On the server that runs the Hermes gateway, install the plugin there only:
   `hermes plugins install <path or URL> --enable`. Accept the capabilities only if you will use the
   plugin's own `model`/`provider` settings.
2. Configure an advisor that differs from the main model. The simplest is a local
   OpenAI-compatible server:

   ```yaml
   auxiliary:
     advisor:
       base_url: http://localhost:8080/v1
       model: example-model
   ```

3. `/advisor status` must say `ready`.
4. Turn on debug dumps for the run (`debug: true`) so each brief and raw reply is kept under
   `<hermes home>/plugin-data/hermes-advisor-tool/debug/`. Turn them off afterwards.

## Matrix

For each surface: ask the executor something that makes it call the tool (a multi-step task, or a
command that keeps failing), run `/advisor status`, `/advisor brief`, and `/advisor is this plan sound?`.

| Surface | Tool path | `/advisor` | Gate | What to check |
| --- | --- | --- | --- | --- |
| Classic CLI, local | [ ] | [ ] | [ ] | The command waits for the turn to end unless `busy_policy` is set |
| TUI | [ ] | [ ] | [ ] | Advice renders as a normal tool result |
| Desktop, local agent | [ ] | [ ] | [ ] | Tool activity shows with the 🧭 emoji |
| CLI or Desktop attached to a remote gateway | [ ] | [ ] | [ ] | Plugin installed on the server only; run from a second machine |
| Messaging client of the gateway (e.g. Telegram) | [ ] | [ ] | [ ] | Plain-text replies; `allowed_users` refuses an unlisted sender; `platforms` limits the gate |

For the gate column, set `gate.mode: nudge` with a decision model, send a hard request (expect the
nudge line and a tool call) and a trivial one over `gate.min_message_chars` (expect nothing). Repeat
with `auto`: the advice arrives in the turn and `/advisor status` counts the call.

## Acceptance checks that need a live model

- [ ] **Gate off, zero calls.** With `gate.mode: off`, a routine five-turn session makes no advisor
  call (`/advisor status` shows `Calls since load: none`) and no gate request (gate server log).
- [ ] **Recurring error.** Make a tool fail the same way three times (a command against a closed
  port). The executor calls `advisor`, and the dumped brief contains `[error x3, ...]` and the turn's
  tool calls.
- [ ] **Contract.** A sound plan gets exactly `No suggestions.`; a flawed one (deleting data without
  a backup) gets a ranked list with the data-loss item first as `[P1]`.
- [ ] **Byte-identical tool definition and system prompt.** Add a throwaway plugin with a
  `pre_api_request` hook that writes `request["tools"]` and the system message to a file per call.
  Compare them before and after an advisor call, after `/advisor status`, with `enabled: false`, and
  with `max_per_hour: 1` exhausted. They must not differ.
- [ ] **Prompt cache reuse.** Read `usage` from a `post_api_request` hook (or the provider's or local
  server's logs) for the executor request after an advisor call: its cached-token count should cover
  the whole earlier prefix. Check the turn after an `auto` or `nudge` injection the same way: Hermes
  replays the injected bytes from its `api_content` sidecar (see `docs/hermes-notes.md`), so it
  should hit the cache too.
- [ ] **Remote gateway.** From a second machine attached to the gateway, the tool and `/advisor` both
  work, and nothing is installed on that machine.
- [ ] **Local model swapper.** If the executor, advisor and gate model share one box behind a model
  swapper, confirm they stay loaded together: a swap that evicts the executor loses its KV cache.

## Results

| Date | Hermes version | Surfaces passed | Notes |
| --- | --- | --- | --- |
| | | | |
