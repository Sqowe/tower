# How Kiro Gateway Handles Reasoning

This document describes what happens to a client's reasoning ("thinking") setting on its way to Kiro, and what happens to the model's reasoning on its way back. It also covers two things that travel the same paths: system-role messages inside a conversation, and the stop reason Kiro reports, including refusals.

Everything stated about Kiro's behaviour was observed against the live API on 2026-10-04. Kiro is undocumented and changes; the gateway is built to notice when it does (see [Learning from Kiro](#4-learning-from-kiro)).

## 1. The short version

| Question | Answer |
|---|---|
| Does the level chosen in my client reach the model? | Yes, for models that have native reasoning. The gateway sends it in Kiro's own `additionalModelRequestFields`. |
| Do I see the model's reasoning? | Yes. Kiro returns a readable summary, and the gateway passes it on as `reasoning_content` (OpenAI) or a `thinking` block (Anthropic). |
| What if the model does not support a level? | The gateway lowers it to the nearest level the model has and sends again. The request does not fail. |
| What if the model has no native reasoning at all? | The settings are dropped and the request is sent again. Fake reasoning, if enabled, covers such models. |
| What if Kiro declines the request? | The client is told explicitly: `finish_reason: "content_filter"` (OpenAI) or `stop_reason: "refusal"` (Anthropic), with Kiro's explanation. |

## 2. Two mechanisms

The gateway can give a model reasoning in two ways. They are alternatives — a request never gets both.

**Native reasoning** uses the model's own thinking. The setting travels to Kiro as data, and the reasoning comes back as separate frames of the response. This is what the Kiro IDE does.

**Fake reasoning** predates native support. The gateway adds instructions to the prompt asking the model to write its thoughts inside `<thinking>` tags, then cuts those tags out of the answer. It works on older models and is the only option for models Kiro gives no thinking control for.

Fake reasoning must not be applied to models that reason natively. On `claude-opus-5` its system prompt paragraph makes Kiro decline the request outright (refusal category `REASONING_EXTRACTION`): the text asks the model to expose its reasoning, and Kiro's safeguard treats that as an extraction attempt.

### How the gateway chooses

The choice is made per request by `plan_reasoning()` in `kiro/reasoning.py`:

| Model | Client set a reasoning level | What happens |
|---|---|---|
| Known to accept native settings | yes | Settings sent natively. No fake reasoning. |
| Known to accept native settings | no | Nothing sent; the model uses Kiro's default. No fake reasoning. |
| Known to reject native settings | either | Fake reasoning, if enabled. |
| Not known yet | yes | Settings sent natively; Kiro's answer decides (see section 4). No fake reasoning. |
| Not known yet | no | Fake reasoning, if enabled — the behaviour before native support existed. |

With `NATIVE_REASONING=false` every request takes the fake reasoning path.

## 3. From the client's setting to Kiro

### What Kiro accepts

One object at the top level of the `generateAssistantResponse` request, next to `conversationState`:

```json
{
  "conversationState": { "...": "..." },
  "profileArn": "...",
  "additionalModelRequestFields": {
    "thinking": { "type": "adaptive", "display": "summarized" },
    "output_config": { "effort": "high" }
  }
}
```

| Field | Values | Meaning |
|---|---|---|
| `thinking.type` | `adaptive`, `disabled` | Think (the model decides how much) or do not think |
| `thinking.display` | `summarized`, `omitted` | Return a readable summary of the reasoning, or only a signature |
| `output_config.effort` | `low`, `medium`, `high`, `xhigh`, `max` | How much effort to spend; more effort costs more credits |

Placement matters. The same fields at the top level of the request or inside `userInputMessage` are accepted and ignored. Inside `thinking`, any key other than `type` and `display` makes Kiro answer with a bare `Improperly formed request` that names no cause, so the gateway builds this object itself and never copies client keys into it.

Defaults differ by model. Without the object, `claude-opus-5` thinks and returns a summary; `claude-sonnet-5` as a rule does not think, and when asked to it hides the text unless `display` is `summarized`.

### OpenAI route (`/v1/chat/completions`)

The setting is `reasoning_effort`.

| `reasoning_effort` | Sent to Kiro |
|---|---|
| not set | nothing |
| `none` | `thinking: disabled` |
| `minimal` | `thinking: adaptive`, `effort: low` |
| `low`, `medium`, `high`, `xhigh`, `max` | `thinking: adaptive`, same `effort` |

`max` is not an OpenAI value. It is accepted because it is the top effort of Claude models and clients built for them send it.

### Anthropic route (`/v1/messages`)

Three places can carry the setting, and real clients use all three:

1. Top-level `thinking` — `{"type": "adaptive" | "enabled" | "disabled", "display": ...}`.
2. Top-level `output_config` — `{"effort": ...}`.
3. Effort-only system messages inside `messages`:

   ```json
   {"role": "system", "content": [], "output_config": {"effort": "high"}}
   ```

   Each one changes the effort from that point of the conversation on. The last one is therefore the effort of the answer being generated, and it wins over the top-level value. The pi SDK sends the level this way for `claude-opus-5`, with a fixed top-level `high` that means nothing by itself.

| Client sends | Sent to Kiro |
|---|---|
| nothing | nothing |
| `thinking.type: disabled` | `thinking: disabled` |
| `thinking.type: adaptive` | `thinking: adaptive` |
| `thinking.type: enabled` with `budget_tokens` | `thinking: adaptive` — Kiro has no token budget, so the budget cannot be passed on |
| an effort, no `thinking` | `thinking: adaptive` plus the effort — on some models an effort alone leaves thinking off |
| `thinking.display: summarized` / `omitted` | passed on |
| `thinking.block_binding`, `budget_tokens`, any other key | not sent |

### Display

When the client wants reasoning but does not say whether to return its text — OpenAI clients cannot say it at all — the gateway asks for `NATIVE_REASONING_DISPLAY` (default `summarized`). An explicit `thinking.display` from an Anthropic client always wins.

## 4. Learning from Kiro

Models differ. On 2026-10-04:

| Models | Efforts | Thinking |
|---|---|---|
| `claude-opus-5`, `claude-sonnet-5`, `claude-opus-4.8`, `claude-opus-4.7` | `low` `medium` `high` `xhigh` `max` | `adaptive` `disabled` |
| `claude-opus-4.6`, `claude-sonnet-4.6` | `low` `medium` `high` `max` | `adaptive` `disabled` |
| `claude-haiku-4.5`, `claude-sonnet-4.5`, `claude-opus-4.5`, `claude-sonnet-4`, `minimax-m2.5`, `qwen3-coder-next` | not supported | not supported |
| `auto` | accepts anything without checking it | |

The gateway does not carry this table. Kiro validates the object strictly and names the allowed values in its HTTP 400 answer, so the gateway reads the answer, corrects the request and sends it again (`send_with_reasoning_negotiation()`):

| Kiro's answer | What the gateway does |
|---|---|
| `additionalModelRequestFields is not supported for this model` | Removes the object, resends, remembers the model as unsupported |
| `... does not have a value in the enumeration ["low", "medium", "high", "max"]` | Remembers the list, lowers the effort to fit, resends |
| `... enumeration ["adaptive", "disabled"]` or `["summarized", "omitted"]` | Remembers the list, removes the value that is not in it, resends |
| `... property 'x' is not defined in the schema` | Remembers it, removes the property, resends |
| any other complaint about the object | Removes the object, resends |
| a 400 about something else | Passes it to the client unchanged |

Kiro's message lists the allowed values but not the property they belong to. The gateway recognises the property from the values.

**Lowering an effort.** The gateway never asks for more than the client did. It picks the highest allowed level that is not above the requested one: `xhigh` on `claude-sonnet-4.6` becomes `high`, not `max`. Only when every allowed level is above the request does it pick the lowest one.

**What is remembered.** Per model, for the lifetime of the process (`ReasoningCapabilities`): whether the settings are accepted, and any lists Kiro named. A value rejected once is not sent twice. Nothing is written to disk — relearning costs one fast rejected request per model.

**The starting list.** `NATIVE_REASONING_MODELS` names models known to accept the settings. Its only job is to keep fake reasoning away from those models from the very first request. Kiro's answers override it in both directions.

**Models not known yet.** One extra safeguard applies: if such a model answers a 400 that does not mention the object, the request is resent once without it. If that succeeds, the object was the cause and the model is remembered as unsupported. If it fails too, the original error goes to the client.

A corrected request is corrected in place, so first-token retries resend the corrected version.

## 5. From Kiro's reasoning to the client

### What Kiro sends

Kiro answers with a binary event stream. Each frame has an event type and a JSON payload:

| Event type | Payload | Meaning |
|---|---|---|
| `reasoningContentEvent` | `{"text": "..."}` | A piece of the reasoning summary |
| `reasoningContentEvent` | `{"signature": "..."}` | Closes the reasoning; opaque |
| `assistantResponseEvent` | `{"content": "..."}` | A piece of the answer |
| `toolUseEvent` | `{"name", "toolUseId", "input", "stop"}` | A tool call, in pieces |
| `metadataEvent` | `{"stopReason", "stopDetails"}` | Why the model stopped |
| `contextUsageEvent` | `{"contextUsagePercentage"}` | Share of the context window used |
| `meteringEvent` | `{"unit", "unitPlural", "usage"}` | Credits spent |

Reasoning comes first, then its signature, then the answer or tool calls. The text is a short summary, not the raw chain of thought.

`AwsEventStreamParser` reads the stream frame by frame and dispatches on the event type. A frame that reports a failure raises `KiroStreamError`. An event type the gateway does not know is logged once as a warning and skipped. (Input that is not a framed stream is still scanned for known payloads.)

### OpenAI route

Reasoning text goes to `reasoning_content` — `delta.reasoning_content` when streaming, `message.reasoning_content` otherwise. The signature has no place in this format and is dropped. Credits appear as `usage.credits_used`.

### Anthropic route

Reasoning becomes a `thinking` content block, as the Anthropic API sends it:

```
content_block_start   {"type": "thinking", "thinking": "", "signature": ""}
content_block_delta   {"type": "thinking_delta", "thinking": "..."}      (repeated)
content_block_delta   {"type": "signature_delta", "signature": "..."}
content_block_stop
```

The block starts with an empty signature and receives Kiro's real one as a delta, because clients append signature deltas to the block's signature. Non-streaming responses carry the same block with `thinking` and `signature` filled in.

A signature that arrives with no reasoning text before it — `display: omitted` — produces no block: there is nothing to show.

### Reasoning in later turns

Clients send earlier `thinking` blocks back with the conversation. The gateway does not pass them to Kiro: its history format has no place for reasoning. They are left out of the request and out of token estimates. `redacted_thinking` blocks, which a conversation moved over from the Anthropic API can contain, are accepted and left out the same way.

### `FAKE_REASONING_HANDLING`

This setting governs reasoning that fake reasoning cut out of the answer. It does not apply to the model's own reasoning, which always goes to `reasoning_content` or a `thinking` block. To hide the model's own reasoning, set `NATIVE_REASONING_DISPLAY=omitted`.

## 6. Stop reasons and refusals

Kiro reports why the model stopped in `metadataEvent`: `END_TURN`, `TOOL_USE`, `CONTENT_FILTERED`. When it declines a request, the stream contains almost nothing else:

```json
{
  "stopReason": "CONTENT_FILTERED",
  "stopDetails": {
    "refusal": {
      "category": "REASONING_EXTRACTION",
      "explanation": "The selected model cannot continue this conversation. ..."
    }
  }
}
```

Before the gateway read this frame, a declined request reached the client as an empty answer with a normal finish reason — indistinguishable from the model saying nothing.

| | OpenAI route | Anthropic route |
|---|---|---|
| Finish | `finish_reason: "content_filter"` | `stop_reason: "refusal"` |
| Explanation | `refusal` field of the delta / message: `"<explanation> (Kiro refusal category: <CATEGORY>)"` | `stop_details: {"type": "refusal", "category": "<category>", "explanation": "..."}` in `message_delta.delta` and in the non-streaming message |
| Content | none; the explanation is never sent as answer text | none |

The explanation is kept out of the answer text on purpose: answer text is replayed to the model on the next turn, and Kiro's explanation is not something the assistant said. Kiro's upper-case category is lower-cased for Anthropic clients (`reasoning_extraction`).

A refusal takes priority over every other finish reason. Without a refusal the finish reason is decided as before — tool calls present, truncation detected, or a normal stop — and only values the two APIs define are ever emitted. Every refusal is also logged as a warning with its category and explanation.

**Failures after HTTP 200.** Kiro can accept a request and fail later; the failure then arrives as a frame (`:message-type: exception`). The gateway raises `KiroStreamError`, and the client gets an error instead of an answer that silently stops. A streaming response has already started by then, so the error is reported inside the stream: as `event: error` on the Anthropic route, and as a `data: {"error": {"message": ..., "type": "kiro_api_error", "code": ...}}` line before `[DONE]` on the OpenAI route. The same applies to any other failure in the middle of a stream, such as a dropped upstream connection.

## 7. System-role messages inside the conversation

Newer Claude models accept `{"role": "system", ...}` entries inside `messages` on the Anthropic API, and clients use them for three different things. Kiro's conversation has only user and assistant turns, so each is mapped (`resolve_system_messages()` in `kiro/converters_anthropic.py`):

| What the message carries | What the gateway does with it |
|---|---|
| Reasoning effort (`output_config.effort`, usually with empty `content`) | Takes it as the request's effort (section 3) and removes the message. It is a setting, not part of the conversation. |
| Tool changes (`tool_addition` / `tool_removal` blocks) | Works out the current tool list (below). |
| Instruction text | Keeps it where it was issued, as user-turn text inside `<system-reminder>` tags. |
| Instruction text before the first turn | Appends it to the system prompt. |

**Why in place.** An instruction issued at turn 5 means "from now on". Moving it to the top of the conversation would rewrite the opening on every update and lose the order in which instructions arrived. The `<system-reminder>` wrapper is the form Anthropic documents for models without system-role support; it tells the model the text comes from the operator, not from the person typing.

**Tool changes.** With mid-conversation tool changes the request declares every tool that ever existed, and the conversation says which are available. Kiro takes one tool list per request, so the gateway sends the current state (`resolve_active_tools()`):

- a tool withdrawn by `tool_removal`, and not added back later, is left out;
- a deferred tool (`defer_loading: true`) is left out until a `tool_addition` names it;
- if the request has a tool search tool (which could load any deferred tool, and which the gateway cannot run), all deferred tools stay;
- every other tool stays, in its declared order.

On the OpenAI route system messages are collected into the system prompt wherever they appear. That behaviour is older and unchanged: the OpenAI format has no notion of a system message taking effect from a point in the conversation.

## 8. Configuration

| Setting | Default | Effect |
|---|---|---|
| `NATIVE_REASONING` | `true` | Send reasoning settings to Kiro natively and return its reasoning. `false` restores the behaviour before native support. |
| `NATIVE_REASONING_DISPLAY` | `summarized` | Display to request when the client does not choose one. `omitted` hides the model's own reasoning. |
| `NATIVE_REASONING_MODELS` | six verified models | Comma-separated starting list of models known to accept the settings. |
| `FAKE_REASONING` | `true` | Fake reasoning for models without native reasoning. |
| `FAKE_REASONING_MAX_TOKENS`, `FAKE_REASONING_BUDGET_CAP`, `FAKE_REASONING_HANDLING`, `FAKE_REASONING_INITIAL_BUFFER_SIZE` | see `.env.example` | Apply to fake reasoning only. |

Which to use:

- **Only models with native reasoning** (Claude 4.6 and newer): `FAKE_REASONING=false`. Nothing is added to prompts, and the response is not scanned for tags.
- **A mix of models**: leave both on. Each request takes the path its model supports.

## 9. Checking that it works

The gateway logs one line per request that carries a reasoning setting:

```
Reasoning settings for 'claude-opus-5': thinking=adaptive, effort=high, display=summarized
```

Other lines worth knowing:

| Log line | Meaning |
|---|---|
| `Native reasoning: 'claude-sonnet-4.6' has no effort 'xhigh', using 'high'` | A level was lowered to fit the model |
| `Native reasoning: 'claude-haiku-4.5' does not accept reasoning settings` | The model has no native reasoning; settings will not be sent to it again |
| `Kiro declined the request to '...': category=..., explanation=...` | A refusal, passed on to the client |
| `Kiro sent an event the gateway does not handle: type='...'` | Kiro added a frame type; if responses look incomplete, start here |
| `Kiro reported a failure inside the response stream` | A failure after HTTP 200 |

Signs that a level takes effect: a later first chunk and more `credits_used` at higher levels, and no reasoning at all when the level is off.

## 10. Client notes

**pi SDK, OpenAI API (`openai-completions`).** The level is sent as `reasoning_effort`, mapped by the model's `thinkingLevelMap` in `models.json`. pi offers `xhigh` and `max` only when the map names them:

```json
"thinkingLevelMap": {
  "off": "none", "minimal": "minimal", "low": "low", "medium": "medium",
  "high": "high", "xhigh": "xhigh", "max": "max"
}
```

**pi SDK, Anthropic API (`anthropic-messages`).** pi takes a model's behaviour from its catalogue by exact model id. `claude-opus-5` gets effort-only system messages, mid-conversation system messages and tool changes; `claude-sonnet-5` gets top-level `thinking` and `output_config`. Kiro-style ids with a dot (`claude-opus-4.8`) do not match catalogue ids (`claude-opus-4-8`) and are treated as plain custom models.

**Reading a refusal in pi.** On the Anthropic route pi shows Kiro's explanation. On the OpenAI route pi shows `Provider finish_reason: content_filter`; the explanation is in the response's `refusal` field and in the gateway log.

## 11. Limits

- **No token budget.** Kiro has effort levels only. `budget_tokens` cannot be honoured.
- **`minimal` is `low`.** Kiro has no level below `low`.
- **Reasoning is not replayed to Kiro.** Earlier reasoning is dropped from history; whether Kiro can take it back is not known.
- **The summary is all there is.** Kiro returns a summary of the reasoning, never the raw text.
- **One request can be sent twice.** The first request with a setting the model rejects costs one extra round trip; later requests do not.
- **Only observed stop reasons are mapped.** `END_TURN`, `TOOL_USE` and `CONTENT_FILTERED` were seen. An output-limit stop reason, if Kiro has one, is not yet mapped to `length` / `max_tokens`; truncation is still detected the older way, from missing completion signals.

## 12. Where the code is

| File | What it does for reasoning |
|---|---|
| `kiro/reasoning.py` | Translating client settings, choosing native or fake reasoning, the per-model registry, correcting and resending rejected requests |
| `kiro/converters_openai.py`, `kiro/converters_anthropic.py` | Reading the client's setting; resolving system-role messages and tool changes |
| `kiro/converters_core.py` | Placing `additionalModelRequestFields`; applying or skipping fake reasoning |
| `kiro/parsers.py` | Reading Kiro's frames: reasoning, signature, stop reason, credits, failures |
| `kiro/streaming_core.py` | Unified events; `KiroStreamError`; refusal text |
| `kiro/streaming_openai.py`, `kiro/streaming_anthropic.py` | `reasoning_content`, `thinking` blocks, refusals in each format |
| `kiro/routes_openai.py`, `kiro/routes_anthropic.py` | Sending through `send_with_reasoning_negotiation()` |
| `kiro/thinking_parser.py` | Fake reasoning: cutting `<thinking>` tags out of the answer |
| `tests/unit/test_reasoning.py` and the `test_*` files of the modules above | Tests, several of them built on a response recorded from Kiro |
