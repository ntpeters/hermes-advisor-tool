# Hermes notes

Answers to the questions the implementation plan left open, read from the Hermes source rather than its
documentation. Paths are relative to the root of the Hermes repository.

**Version read:** Hermes Agent v1.0.7 (2026.9.24, stable). This is the minimum the plugin supports
(`requires_hermes: ">=1.0.7"` in `plugin.yaml`).

## Hooks

### `pre_llm_call` fires once per user turn

`agent/turn_context.py` `_collect_pre_llm_call_context` runs once while the turn is built, before
turn-start compaction and before the tool-calling loop. It does not run again before each model call
inside the turn. Its payload:

| Field | Notes |
| --- | --- |
| `session_id`, `task_id`, `turn_id` | `turn_id` is new each turn |
| `user_message` | The raw user message (string or content parts) |
| `conversation_history` | `list(messages)`: the whole history, **already ending with the current user message** (appended just before the hook) |
| `is_first_turn`, `model`, `platform` | `model` is the executor's model |
| `sender_id` | `agent._user_id`; empty for local CLI and Desktop sessions |
| `parent_session_id` | Set in subagent sessions |

Consequence: a snapshot taken here does not contain the current turn's tool calls. The plugin closes
that gap with a per-turn ledger fed by `post_tool_call`, reset in `pre_llm_call`. The brief must not
render the current user message twice.

The hook is time-bounded: `pre_llm_call` is in `_HOOK_TIMEOUT_BOUNDED_HOOKS`
(`hermes_cli/plugins_dispatch.py`), so a callback that runs past `plugins.hook_callback_timeout`
(default 30 s, maximum 600 s) is abandoned and the turn continues without its context. The worker
thread is not killed. The `auto` gate path therefore clamps its consult timeout below that limit.

### Returned context is replayed, so it costs no cache miss

A `{"context": ...}` return is appended to the current user message. The developer guide calls this
ephemeral and says nothing is persisted, but that is out of date: `agent/turn_context.py`
`_stamp_api_content_sidecar` stores the exact bytes sent, injection included, in an `api_content`
sidecar (the `messages.api_content` column) and leaves the clean text in `content`. When history is
replayed, `api_content` is substituted for `content`, so turn N+1 sends turn N's user message
byte for byte. Hermes' own `tests/agent/test_api_content_sidecar.py`
`test_next_turn_replays_previous_turn_bytes` checks this end to end against a mock provider, with the
history reloaded from the store. **So a `nudge` or `auto` injection does not break the next turn's
prompt cache.** Multimodal (list) user messages get the context as a durable text part instead, with
the same effect.

Exceptions, all on Hermes' side:

- The Codex app-server runtime (`api_mode: codex_app_server`) bypasses the request build: the
  injection is never sent, so `nudge` and `auto` have no effect there.
- Hermes' redaction of an expired dangerous-command confirmation drops that message's sidecar.
- Compaction rewrites the history, which rebuilds the cache anyway.

The conversation history Hermes passes to plugins keeps the clean `content` (and the sidecar key),
which is what the brief uses. Per-hook context over 10,000 characters is spilled to a file
(`agent/hook_output_spill.py`); the advisor's advice is far shorter.

### `post_tool_call` carries `session_id`

`tools/calls.py` `_emit_post_tool_call_hook` fires for registry tools and, through
`agent/inline_tool_executors.py`, for inline tools. Payload: `tool_name`, `args`, `result`,
`task_id`, `session_id`, `tool_call_id`, `turn_id`, `api_request_id`, `conversation_id`,
`duration_ms`, `status` (`ok` or `error`), `error_type`, `error_message` and `middleware_trace`.
No `task_id` mapping is needed: the ledger keys on `session_id` and uses `status` and `error_message`
directly. It is time-bounded like `pre_llm_call`, so the callback must stay cheap.

### Session lifecycle

| Hook | When | Use in the plugin |
| --- | --- | --- |
| `on_session_end` | End of **every** `run_conversation` call, so every turn | Not used: evicting here would drop history and prior advice between turns |
| `on_session_finalize` | CLI, TUI or gateway tears a session down | Evict |
| `on_session_reset` | `/new`, `/reset` | Evict |
| `on_session_delete` | Delete or archive commits; may carry `deleted_ids` | Evict |
| `post_compaction` | A compaction committed; carries `session_id` and `old_session_id` (set only when compaction rotated the id) | Re-key the store from `old_session_id` to `session_id` |

## Tool handler

`tools/registry.py` `dispatch` filters the keyword arguments to those the handler's signature accepts.
`tools/calls.py` `_execute_tool` supplies `task_id`, `session_id` and `conversation_id`, plus
`user_task` and, in plugin session forks, `turn_origin`. There is no sender ID or platform, so both are
captured per session at `pre_llm_call`. So is the executor `model`, which backs the rule that an
advisor model equal to the main model is refused.

`register_tool(..., default_platforms=())`: an empty tuple puts the toolset on every platform until the
user saves a choice in `hermes tools`. Gateway sessions therefore get the tool with no extra setting.

## Slash command handler

`ctx.register_command(name, handler, description, args_hint, argument_mode, busy_policy)`. A handler that
declares them receives the keywords `session_id`, `session_key`, `platform`, `source` (a
`SessionSource` with `user_id` when the gateway dispatched it) and `side_question_token`. Every surface
passes them. Handlers run in the gateway process that owns the session, also for the classic CLI. They
must return text, not `print()`, and must take the working directory from
`agent.runtime_cwd.resolve_agent_cwd()`, not `os.getcwd()`.

Upstream used a module-wide "last session" fallback for `/advisor`. On a shared gateway, that hands one
session's transcript and sender ID to another. The command now uses its own `session_id`.

**A `/advisor` reply is shown to the user only.** `gateway/session_commands.py` returns the handler's text
as the command reply; it is not a model turn and is not added to the conversation. Feeding it to the
executor would need a `pre_llm_call` injection on the next turn, which v1 does not do.

## Plugin LLM access

`ctx.llm` is `agent.plugin_llm.PluginLlm`. `complete(messages, *, provider, model, temperature, max_tokens,
timeout, agent_id, profile, purpose, task)` returns `PluginLlmCompleteResult(text, provider, model,
agent_id, usage, audit)`. It has **no** reasoning-effort, logprobs or `extra_body` argument.

- `provider=` and `model=` are gated by the capabilities `llm.provider_override` and `llm.model_override`
  (`hermes_cli/plugin_capabilities.py`), which mirror into `plugins.entries.<id>.llm.allow_*_override`.
  Optional allowlists live in `allowed_providers` and `allowed_models`. A denied override raises
  `PluginLlmTrustError`. `ctx.has_capability(id)` probes the grant.
- `task=` may name an **auxiliary task the plugin registered itself** with
  `ctx.register_auxiliary_task(key, display_name, description, defaults, inherit_from)`, and needs no grant.
  The operator configures the task under `auxiliary.<key>` (`provider`, `model`, `base_url`, `api_key`
  or `key_env`, `timeout`, `reasoning_effort`, `extra_body`). It also appears in the `hermes model`
  picker, the dashboard and Desktop. `defaults` are kept verbatim and merged under the operator's block.
- `agent/auxiliary_client.py` `_get_task_extra_body` folds the task's `reasoning_effort` into the
  request, and `_resolve_task_provider_model` gives explicit `provider`/`model` arguments priority over
  the task's. So an explicit model passed with `task=` keeps the task's reasoning effort.

The plugin therefore registers two auxiliary tasks, `advisor` and `advisor_gate`, and calls
`ctx.llm.complete(task=...)`. The plugin's `model`/`provider` settings, when set, are passed as overrides
and need the grants. Left empty, the route comes from `auxiliary.advisor`, which can point at a local
OpenAI-compatible server with no grant. `reasoning_effort` and the timeout reach the task as
registration `defaults`, read when the plugin loads.

Logprobs are not reachable through `ctx.llm`. `gate.score_mode: logprob` therefore works only on the
`gate.base_url` path and falls back to `binary` on the `llm.py` path.

`agent.auxiliary_client` is not on the public plugin API list
(`apps/docs/content/en/developer-guide/plugins/public-api.md`). `hermes plugins validate` warns, without
failing, on importing it. The plugin keeps upstream's `call_llm` only as a guarded fallback for a host
with no `ctx.llm`.

Other public helpers used: `ctx.redact_text(text, force=True)`, `ctx.get_config(dotted_key, default)`
(reads `plugins.entries.<id>.settings`, then the legacy `config` subtree),
`agent.secret_scope.get_secret(name)` (the profile-scoped `.env`, which `os.environ` does not see on a
multi-profile gateway), `plugins.plugin_storage.plugin_data_dir(name)` and
`agent.runtime_cwd.resolve_agent_cwd()`.

## Configuration schema

`config_schema` in `plugin.yaml` is flat. `hermes_cli/plugins_manifest.py` `validate_config_schema`
checks `settings[key]` for each top-level key. It accepts no nested or dotted keys. The nested `gate.*`
settings are therefore declared as one `gate` key of type `dict`, which Desktop renders as a JSON editor.
Each nested key is documented in the README. Types accepted: `str`, `int`, `float`, `bool`, `list`,
`dict`, `secret`.

Upstream read its settings flat from `plugins.entries.advisor.*`, not from `.settings`. The
migration reads upstream's flat keys only under the new plugin ID
(`plugins.entries.hermes-advisor-tool.<key>`, then `.config.<key>`), never from
`plugins.entries.advisor`, which is the marketplace `advisor` plugin's namespace.

## `plugins.isolation: host`

With `host`, an agent's user-installed plugins run in one plugin-host process per agent. Tools, hooks and
slash commands all run there, so the in-memory store is shared between hook callbacks and tool
handlers. Values cross the pipe as JSON, which the conversation history and the plugin's results are.
`hermes plugins validate` on the upstream code reports that it runs in the host.

## Subagents

`agent/subagents/spawn.py` gives a child the parent's toolsets minus `DELEGATE_BLOCKED_TOOLS`, so
subagents see the `advisor` tool. Each child has its own `session_id` (with `parent_session_id`) and
its own `pre_llm_call`, so it gets its own history snapshot, ledger and per-turn cap. Children have no
sender ID and share the operator's hourly bucket. v1 leaves the tool available to subagents.

## `hermes plugins validate`

On the untouched upstream code it passes. It checks the manifest, `requires_hermes`, `config_schema`
shape, `requires_env`, loadability, declared tools, hooks and middleware against what `register()`
registers, built-in tool collisions, a security scan and core overrides. It warns on private core
imports.

### Checked end to end

`hermes --run-module cProfile -o <file> <script>` runs a script inside Hermes' own environment. With
it, the plugin was loaded by Hermes' real plugin manager in a scratch `HERMES_HOME`, with
`auxiliary.advisor` pointed at a loopback stub. Hermes registered both task slots, `/advisor status`
reported ready with no capability grant, and the advisor request carried `model` from
`auxiliary.advisor`, `reasoning: {effort: high}` from the task's defaults, and the key from its
`key_env`. The gate's direct request carried `max_tokens: 8` and `temperature: 0`, and `auto`
injected the normalised advice.

The advisor request carried **no `max_tokens`**. `agent/auxiliary_client.py` `_forwards_max_tokens`
forwards it only where a route needs or honours it: the Anthropic Messages wire, OpenRouter, NVIDIA,
Gemini native, Hermes-managed local servers, MoA reference slots, and provider profiles that opt in.
On a plain OpenAI-compatible endpoint the server's default applies, so the plugin's `max_tokens`
only takes effect on those routes. This is Hermes policy; the README says so.

## Not verified here

- Whether the advisor tool's result is stored verbatim. Results go through `transform_tool_result` and
  the normal tool-result size limits. The advisor's results are short and deterministic in shape, so
  this was not traced further.
- Prompt-cache reuse after an advisor call and after a gate injection, measured on a live provider's
  usage fields. Hermes' own tests cover the replay; this plugin's run has not measured it.
