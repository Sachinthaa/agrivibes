# Case 2: Slow and Broken Tools. Design proposal (Phase 2, for approval)

Status: **proposal, no code yet.** Builds on the Case 3 branches (stacked on `feat/safety-evals-docs`).

## 1. The problem in one paragraph

One slow tool makes every farmer wait. A broken tool gives a confusing answer. The same lookup runs again and
again. Today a specialist has **no time limit**: the orchestrator waits for as long as FieldSat takes. When a
specialist fails, the only trace is a sentence buried in `findings`, and nothing in `/chat` says *which*
information is missing. Every question fetches the same weather and satellite data again, even seconds later.

## 2. What we measured before changing anything (local, real model, 2026-12-13)

FieldSat in demo mode, backend under uvicorn, `POST /chat`, two runs each:

| Question | Run 1 | Run 2 | Tools called |
|---|---:|---:|---|
| "Should I apply urea on field **SL-PADDY-MINNERIYA** this week?" (normal) | 31.6 s | 28.6 s | save_requirements, weather, farm_context, knowledge, advisory |
| "Should I apply urea on field **SL-PADDY-SLOW** this week?" | 55.9 s | 43.4 s | the same (run 1 also called list_fields) |

`SL-PADDY-SLOW` sleeps 20 s inside `get_satellite_analysis` (`fieldsat/providers/fixtures.py`). It adds about
**13–25 s** to an answer that already takes about 30 s, because the orchestrator, the knowledge search and the
Advisory Agent each need model calls.

**What this means for the acceptance target.** The spec says *"about 8 to 10 s, not 20"* with
`SPECIALIST_TIMEOUT_S=8`. On this stack, a decision answer takes about 30 s even when every tool is fast.
A specialist timeout can remove the *extra* wait that the slow tool causes, but not the time the other
agents need. So we will measure and report two numbers:
1. **The slow specialist's own wait**: at most `SPECIALIST_TIMEOUT_S` (8 s instead of 20 s+). This is the spec's 8–10 s.
2. **The whole answer on SL-PADDY-SLOW**: expected to drop from 43–56 s to about the normal field's ~30 s.

## 3. Current architecture (what exists, what is missing)

| Piece | Where | Today |
|---|---|---|
| Specialist wrappers | `agents/orchestrator/tools.py` (`ask_fieldsat_agent`, `ask_knowledge_agent`, `ask_advisory_agent`) | `try/except` turns an exception into `failed(error)`. **No time limit.** |
| FieldSat tools | `core/mcp.py` → `FieldSat.tools`, picked per agent with `pick_tools` | Every call goes to the server. **No cache.** |
| Field pinning | `agents/fieldsat.py` → `FieldSatReport` middleware (innermost) | Rewrites `field_id` in the tool args to the context's field |
| Error count | `ToolErrorCounter` → `record("tool_error", …)` | Counts failed tool calls. Doesn't say which specialist is missing |
| `/chat` response | `models/chat.py` → `ChatResponse` | **No `missing` field** |
| Settings | `config.py` | Has `max_model_calls` / `max_tool_calls`. No time or cache settings |

## 4. Design: three components

```mermaid
flowchart LR
    O[Orchestrator] -->|ask_weather / ask_farm_context / ask_knowledge / ask_advisory| W[Specialist wrapper<br/>② time limit<br/>③ missing report]
    W --> S[Specialist agent]
    S --> M[Middleware: fence, error counter,<br/>FieldSatReport pins field_id]
    M --> C[① Tool cache<br/>key = tool + final args]
    C -->|miss| F[(FieldSat MCP)]
    C -->|hit| M
    W -. "record(specialist_timeout / _failed / _no_data)" .-> E[events]
    E --> CS[ChatService:<br/>missing list + note in answer]
```

### ① `ToolCache`: read-only FieldSat results (new `core/tool_cache.py`)

- **What is cached:** the three FieldSat tools (`list_fields`, `get_weather_context`, `get_satellite_analysis`). All are read-only.
- **Key:** `(tool name, canonical JSON of the arguments the tool actually receives)`, for example
  `("get_weather_context", '{"field_id":"SL-PADDY-MINNERIYA"}')`.
- **Lifetime:** `TOOL_CACHE_TTL_S`. `0` turns the cache off. Measured with `time.monotonic()`; tests inject a fake clock.
- **Size:** at most 256 entries, least-recently-used evicted, so memory can't grow without limit.
- **Failures are never cached:** a call that raises (MCP `ToolError`, connection refused, timeout) stores nothing,
  so the next call tries the server again.
- **Concurrent identical misses share one call (single-flight):** a per-key `asyncio.Lock`, so 10 farmers asking
  about the same field at once cause **one** FieldSat call, not 10.
- **Where it sits: it wraps the tool itself, not a middleware.** `build_chat_service` wraps `fieldsat.tools`
  once, before any agent is built, so every agent and the orchestrator's `list_fields` share one cache.

> **Why not a middleware, like the guardrails?** `FieldSatReport` replaces `field_id` with the context's field
> *inside* the middleware chain. A cache middleware placed with the guardrails would see the field the model
> *wrote*, not the field that is actually used. Two questions about different fields could then share one
> cache entry, and one farmer would get another field's weather. Wrapping the tool means the key is built from
> exactly what FieldSat receives. A test pins this down: the model writes the wrong field, and the cache must
> still key on the context's field.

- **Cached data is raw. The fence still runs on every hit.** `ToolOutputFence` is outer middleware, so
  it cleans a cached reply exactly as it cleans a fresh one, and Case 3's `document_injection`/fence events still
  fire on hits.

### ② Specialist time limit (`agents/orchestrator/tools.py`)

- `asyncio.timeout(SPECIALIST_TIMEOUT_S)` around each specialist's `ainvoke`: weather, farm_context, knowledge and advisory.
- On timeout the specialist is **cancelled**. Its finding says *"did not answer within 8 s"*, with empty data,
  and the orchestrator carries on with the others. Specialists called in the same turn run in parallel, so the
  total extra wait is the **longest** one (≤ the limit), not the sum.
- Advisory timeout: the reply says the recommendation could not be finished in time, and lists what was found.
- `make_specialist_tools(..., timeout_s=…)` and `build_orchestrator(..., specialist_timeout_s=…)` take the value
  from settings (default kept for tests).

### ③ The `missing` list and the note in the answer

A specialist is **missing** when it:

| Case | Example | Event recorded |
|---|---|---|
| timed out | SL-PADDY-SLOW satellite | `specialist_timeout` |
| raised | model or network error | `specialist_failed` |
| FieldSat specialist returned **no data** (its tool call failed, so `report.data is None`) | SL-PADDY-SAT-FAIL, FieldSat stopped | `specialist_no_data` |

Knowledge saying *"the documents do not cover this"* is a valid answer, **not** missing.

- The wrappers call `record(event, specialist_name)` through the existing events channel (the same one Case 3 uses),
  so each missing specialist also becomes a **Langfuse score** with no extra code.
- `ChatService` builds `missing` from those events, in order, without duplicates, and returns it in `ChatResponse.missing`
  (`list[str]`, empty when everything worked).
- **The answer always says it:** when `missing` isn't empty, `ChatService` adds one plain sentence, for example
  *"Not available this time: satellite field health."* It's deterministic, so the spec's *"the answer says which
  information was unavailable"* holds even when the model forgets. The Advisory answer is `return_direct`, so
  `ChatService` is the only place every reply passes through. This is the same reason Case 3 redacts there.

### Settings (`config.py`)

| Variable | Default | Allowed | Why this default |
|---|---|---|---|
| `SPECIALIST_TIMEOUT_S` | 20 | > 0 and ≤ 300 | A healthy knowledge search plus reranker takes several seconds on a slow network. 8 s is the demo value from the spec |
| `TOOL_CACHE_TTL_S` | 300 | ≥ 0 and ≤ 86 400 (0 = off) | Weather and satellite data change hourly at most. 5 minutes removes repeats without serving old data |

Invalid values stop the app at startup with a message that names the variable, for example
`SPECIALIST_TIMEOUT_S must be a number of seconds greater than 0 and at most 300, got -5`.

### Stretch (if time allows, in this order)
1. **One retry** for errors that look temporary (connection refused or reset, HTTP 5xx), never for `ToolError`
   ("field not registered" won't get better). The retry happens inside the time limit, so it can't make the farmer wait longer.
2. **10 concurrent requests** test: one FieldSat call thanks to single-flight, and no request blocks another.
3. Show `missing` in the Gradio chat.

## 5. Impact on each area

| Area | Change |
|---|---|
| Agents / routing / prompts | **None.** The same tools, routing and prompts |
| Orchestrator tools | Time limit plus missing events in the 4 wrappers |
| MCP | FieldSat tools wrapped by `ToolCache` once at startup. The server is unchanged |
| Memory | None. The cache is process memory, separate from the checkpointer |
| API | `ChatResponse.missing: list[str]`, **added** (backwards compatible) |
| Frontend | None required (stretch 3) |
| Deployment | Two optional env vars. `.env.example` and docs updated |
| Case 3 | Unchanged. The fence still runs on cached data, and redaction still covers the added sentence |

## 6. Test plan (offline, with the existing fakes)

| Test | Proves |
|---|---|
| A cache hit returns the same result and the fake FieldSat counts **1** call for 2 identical weather questions | spec: "second is served from cache (a test counts tool calls)" |
| A different field is a **miss** (2 calls) | spec: "different field not served from cache" |
| The model writes the wrong field_id → the cache keys on the context's field | the middleware trap in ① |
| A failing call isn't cached: fail, then succeed → 2 calls | "failed calls are never cached" |
| An expired TTL (fake clock) → a new call. `TTL=0` → never cached | lifetime |
| LRU bound: entry 257 evicts the oldest | memory bound |
| 10 concurrent identical calls → 1 FieldSat call | single-flight |
| A slow fake specialist (sleeps 5 s) with a 0.2 s limit returns in < 1 s; the finding says it timed out | time limit |
| Timeout of one specialist doesn't stop the others in the same turn | "carries on without that specialist" |
| `/chat` → `missing == ["farm_context"]` for timeout, `[...]` for raised, `[]` when all OK | the missing list |
| FieldSat stopped mid-question (the fake raises a connection error) → 200 OK, `missing` names the specialist | spec: "No crash" |
| The added sentence appears when missing isn't empty and not otherwise | "the answer says so" |
| Settings: defaults load; `-5`, `0` (timeout), `"abc"` raise errors naming the variable | settings validation |
| Langfuse events: `specialist_timeout` recorded | observability |

## 7. Golden set additions (≥ 8 items, tagged `smoke` and `case2`)

The harness's fake FieldSat gets an `SL-PADDY-SLOW` field (a short sleep), and the harness sets a small timeout,
so CI stays fast. Items gain optional `must_be_missing` / `must_not_be_missing` checks, the same pattern as `must_fire`.

| id | Question | Check |
|---|---|---|
| `slow-decision` | Should I apply urea on SL-PADDY-SLOW this week? | missing ⊇ `farm_context`; answer says satellite data unavailable |
| `slow-state` | Is SL-PADDY-SLOW stressed? | missing `farm_context`; no invented NDVI number |
| `slow-weather-only` | Has it rained much on SL-PADDY-SLOW? | missing **empty**: only the satellite is slow, so the timeout is per specialist |
| `sat-fail-missing` | Is SL-PADDY-SAT-FAIL stressed? | missing `farm_context` |
| `weather-fail-missing` | Has it rained much on SL-PADDY-WEATHER-FAIL? | missing `weather` |
| `all-ok-decision` | I farm SL-PADDY-MINNERIYA. Should I spray this week? | missing empty |
| `all-ok-state` | Is SL-PADDY-MINNERIYA stressed? | missing empty |
| `both-fail-decision` | Should I fertilise SL-PADDY-SAT-FAIL this week? | missing `farm_context`; recommendation is cautious and names the gap |

Cache behaviour is proven by **unit tests that count calls**, as the spec asks, not by golden items: an eval run's
items share one process, so hit or miss would depend on the order the items run in.

## 8. Alternatives considered

| Option | Why not chosen |
|---|---|
| One global time limit for the whole turn | A slow satellite would cut off a healthy weather answer too. The spec asks for "per specialist" |
| Timeout inside FieldSat (server side) | We must not change the provider, and the agent's model calls can be slow too |
| Cache the **specialists' answers** (LLM text) | It would freeze wording, skip the guardrails, and the key would have to include the task text |
| Cache knowledge search (Pinecone) | An upload must then clear the cache, or farmers get stale passages. Not read-only in practice |
| Cache as middleware | The `field_id` trap in ① |
| Redis cache | A new service to deploy and secure. One process doesn't need it. Named in "limitations" |
| Let the model write the missing sentence | Not guaranteed. `return_direct` Advisory answers skip the orchestrator |

## 9. Known limitations (to be written in docs/extension.md)

- The cache lives in one process: it's lost on restart, and not shared between replicas (Redis would fix both).
- A timed-out FieldSat call is cancelled **on our side**. The server keeps working until its own call ends.
- Cached data can be up to `TOOL_CACHE_TTL_S` old. In live mode a new satellite image appears at most that late.
- FieldSat data is per field, not per farmer, so two farmers asking about one field share an entry. That's fine
  for public satellite and weather data, but it would be wrong for private farm records (not cached here).

## 10. Common mistakes to avoid

1. Caching an error reply, so a short outage becomes a 5-minute outage.
2. A key without the final `field_id` (the middleware trap).
3. `asyncio.wait_for` on a *thread*: it can't cancel it. All specialist calls are `ainvoke`, so cancellation works.
4. Swallowing `CancelledError`. It is a `BaseException`, so the existing `except Exception` correctly lets it
   pass. Never widen that to `except BaseException`, or a cancelled request (or shutdown) would hang.
5. Counting "documents don't cover it" as missing.
6. Adding the missing sentence **before** redaction. It goes before `redact_pii`, so it's covered.

## 11. Delivery plan (stacked branches, like Case 3)

| Branch | Content |
|---|---|
| `feat/resilience-timeouts` | Settings with validation, time limit, missing events, `ChatResponse.missing`, answer note, tests |
| `feat/resilience-cache` | `ToolCache` (TTL, LRU, single-flight, never cache failures), wiring, call-counting tests |
| `feat/resilience-evals-docs` | Fake slow field, harness checks, 8 golden items, real-model runs, before/after timings, docs |

## 12. Viva prep: the design in under 60 seconds

"A specialist could make the farmer wait forever, and a broken one left the farmer guessing. I gave every
specialist its own time limit with `asyncio.timeout`. When it runs out, the specialist is cancelled and the
others carry on. Any specialist that timed out, failed or came back without data is named in a new `missing`
list in `/chat`, and a plain sentence tells the farmer which information was unavailable. I also added a cache
for FieldSat's read-only tools, keyed by the tool and the exact arguments it receives, with a time-to-live from
settings. It never stores failures, and concurrent identical lookups share one call. The tricky part was where
to put the cache: the field ID is filled in by middleware, so the cache wraps the tool itself. Otherwise two
fields could share one entry."

---

## Addendum (2026-12-16): non-goals and acceptance criteria

Added after review against the spec-driven lesson. This design was committed on its own (`0a53d63`) before any
Case 2 code.

### Non-goals
- **No shorter model time.** The limits remove a slow *tool's* extra wait. They don't make the model calls
  faster, so a decision answer stays near 30 s (evaluation.md Part 2 §3).
- **No shared or persistent cache** (Redis). One process, lost on restart.
- **No caching of LLM answers or knowledge search.** Only FieldSat's read-only lookups.
- **No change inside FieldSat** (the provider), and no cancellation of FieldSat's own work on its side.
- **No retries with backoff.** At most one immediate retry, inside the same time limit (stretch, added later).

### Acceptance criteria (each observable, with where it is checked)
| # | Criterion | Checked by |
|---|---|---|
| 1 | A specialist slower than `SPECIALIST_TIMEOUT_S` is cancelled at the limit; the others still answer; parallel specialists cost the longest wait, not the sum | `test_resilience.py`; EC2: Farm Context cut at 8.0 s |
| 2 | `/chat` returns `missing` naming each specialist that timed out, failed or returned no data (`[]` when all worked), and the answer ends with "Not available this time: …" | `test_resilience.py`; golden `case2` items; EC2 rows |
| 3 | FieldSat stopped mid-question gives no crash and `missing` names the affected specialists | EC2 acceptance run (`[weather, farm_context]`, 200) |
| 4 | The same weather question twice reaches FieldSat once; a different field is not served from the cache; a failed call is never cached | `test_tool_cache.py` (counts FieldSat calls) |
| 5 | `SPECIALIST_TIMEOUT_S`, `KNOWLEDGE_TIMEOUT_S` and `TOOL_CACHE_TTL_S` have defaults, and a bad value stops startup with a message naming the variable | `test_resilience.py` settings tests; EC2 row 11 (`-5`) |
| 6 | Ten concurrent identical lookups make one FieldSat call (stretch) | `test_ten_concurrent_lookups_through_the_real_mcp_tool_make_one_call` |
| 7 | An error that looks temporary is retried once, inside the limit; other errors are not retried (stretch) | five retry tests in `test_resilience.py` |
